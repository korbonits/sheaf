"""Prithvi Earth Observation backend.

Requires: pip install "sheaf-serve[earth-observation]"
Library:  torch + timm + einops; model code and weights from the HuggingFace Hub

Supported models (HuggingFace Hub):
  "ibm-nasa-geospatial/Prithvi-EO-1.0-100M"    — 100M params, 6 HLS bands, T=3
  "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"    — 300M params, flexible bands/time
  "ibm-nasa-geospatial/Prithvi-EO-2.0-600M"    — 600M params
  "ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL" — 5M params (also 100M/300M/600M -TL)

Prithvi repos are not transformers models: each ships its architecture as
``prithvi_mae.py`` next to a ``.pt`` checkpoint and a ``config.json``.
``load()`` downloads and **executes that file from the model repo**, the same
trust decision as ``trust_remote_code=True``.  Pin ``revision`` to a commit
hash to fix the code that runs.

Prithvi is a masked-autoencoder (MAE) ViT trained on Harmonized Landsat
Sentinel-2 (HLS) data at 30 m resolution.  It is an image-only backbone;
there is no text encoder.

Input convention
----------------
``SatelliteRequest.pixels_b64`` must encode a float32 array of shape
(n_time, n_bands, height, width).  For Prithvi EO 1.0 the expected shape
is (3, 6, 224, 224); for EO 2.0 the temporal and channel dimensions are
flexible.

Standard HLS band order (must match the model's training bands):
  ["blue", "green", "red", "nir08", "swir16", "swir22"]

Normalization
-------------
When ``SatelliteRequest.normalize=True`` (default), per-band z-score
normalization is applied using the ``mean`` and ``std`` statistics in the
model repo's ``config.json``.  These match the HLS training distribution
(raw HLS reflectance, scaled by 10000).  If your data is already
normalized, set ``normalize=False``.

Pooling
-------
``pooling="mean"`` (default) averages the patch tokens of the final encoder
layer; ``pooling="cls"`` takes the CLS token.

Output
------
Returns a ``SatelliteResponse`` with a scene-level embedding of shape
``(dim,)`` where ``dim`` is the model's hidden size (e.g. 1024 for 300M).
"""

from __future__ import annotations

import base64
import importlib.util
import json
from typing import Any

import numpy as np

from sheaf.api.base import BaseRequest, BaseResponse, ModelType
from sheaf.api.satellite import SatelliteRequest, SatelliteResponse
from sheaf.backends.base import ModelBackend
from sheaf.registry import register_backend


@register_backend("prithvi")
class PrithviBackend(ModelBackend):
    """ModelBackend for Prithvi Earth Observation embeddings.

    Loads a Prithvi model checkpoint from HuggingFace Hub, applies
    per-band normalization (optional), runs the encoder, and returns
    a mean-pooled or CLS scene embedding.

    Args:
        model_name: HuggingFace model ID.
            "ibm-nasa-geospatial/Prithvi-EO-2.0-300M" (default)
        device: "cpu", "cuda", or "mps"
        revision: Branch, tag or commit of the model repo.  load() executes
            the repo's prithvi_mae.py; a commit hash pins that code.
    """

    def __init__(
        self,
        model_name: str = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M",
        device: str = "cpu",
        revision: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._revision = revision
        self._model: Any = None
        self._mean: list[float] | None = None
        self._std: list[float] | None = None

    @property
    def model_type(self) -> str:
        return ModelType.GEOSPATIAL

    def load(self) -> None:
        try:
            import torch  # ty: ignore[unresolved-import]
            from huggingface_hub import (  # ty: ignore[unresolved-import]
                hf_hub_download,
                list_repo_files,
            )
        except ImportError as e:
            raise ImportError(
                "torch and huggingface_hub are required for the Prithvi backend. "
                "Install them with: pip install 'sheaf-serve[earth-observation]'"
            ) from e

        def fetch(filename: str) -> str:
            return hf_hub_download(self._model_name, filename, revision=self._revision)

        checkpoints = sorted(
            f
            for f in list_repo_files(self._model_name, revision=self._revision)
            if f.endswith(".pt")
        )
        if not checkpoints:
            raise RuntimeError(f"No .pt checkpoint in {self._model_name}")

        with open(fetch("config.json")) as fh:
            cfg = json.load(fh)["pretrained_cfg"]
        self._mean, self._std = cfg.get("mean"), cfg.get("std")

        spec = importlib.util.spec_from_file_location(
            "_sheaf_prithvi_mae", fetch("prithvi_mae.py")
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot import prithvi_mae.py from {self._model_name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        model = module.PrithviMAE(**cfg)
        # EO-1.0 keeps a legacy checkpoint next to the current one; the current
        # one sorts last.
        state = torch.load(
            fetch(checkpoints[-1]), map_location="cpu", weights_only=True
        )
        # Position embeddings are fixed sin-cos buffers the model recomputes;
        # the stored ones are sized for the pretraining grid.
        state = {k: v for k, v in state.items() if "pos_embed" not in k}
        model.load_state_dict(state, strict=False)
        self._model = model.to(self._device)
        self._model.eval()

    def validate_request(self, request: BaseRequest) -> None:
        if (
            isinstance(request, SatelliteRequest)
            and request.normalize
            and self._mean is not None
            and len(self._mean) != request.n_bands
        ):
            raise ValueError(
                f"normalize=True needs {len(self._mean)} bands to match the "
                f"model's statistics, got {request.n_bands}; send the model's "
                "bands or set normalize=False"
            )

    def predict(self, request: BaseRequest) -> BaseResponse:
        if not isinstance(request, SatelliteRequest):
            raise TypeError(f"Expected SatelliteRequest, got {type(request)}")
        return self._run(request)

    def batch_predict(self, requests: list[BaseRequest]) -> list[BaseResponse]:
        return [self.predict(r) for r in requests]

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    def _run(self, request: SatelliteRequest) -> SatelliteResponse:
        import torch  # ty: ignore[unresolved-import]

        if self._model is None:
            raise RuntimeError("Backend not loaded. Call load() first.")

        # Decode: (n_time, n_bands, H, W)
        pixels = np.frombuffer(
            base64.b64decode(request.pixels_b64), dtype=np.float32
        ).reshape(request.n_time, request.n_bands, request.height, request.width)

        if request.normalize:
            pixels = self._normalize(pixels)

        # (n_time, n_bands, H, W) → (1, n_bands, n_time, H, W)
        pixel_tensor = (
            torch.from_numpy(np.ascontiguousarray(pixels.transpose(1, 0, 2, 3)))
            .unsqueeze(0)
            .to(self._device)
        )

        with torch.no_grad():
            # final encoder layer: (1, 1 + n_patches, hidden_size), CLS first
            hidden = self._model.forward_features(pixel_tensor)[-1][0]

        if request.pooling == "cls":
            emb = hidden[0]
        else:
            emb = hidden[1:].mean(dim=0)

        return SatelliteResponse(
            request_id=request.request_id,
            model_name=request.model_name,
            embedding=emb.cpu().float().tolist(),
            dim=int(emb.shape[0]),
            n_time=request.n_time,
        )

    def _normalize(self, pixels: np.ndarray) -> np.ndarray:
        """Per-band z-score with the model's training statistics.

        pixels shape: (n_time, n_bands, H, W)
        """
        if self._mean is None or self._std is None:
            return pixels
        means = np.array(self._mean, dtype=np.float32)[None, :, None, None]
        stds = np.array(self._std, dtype=np.float32)[None, :, None, None]
        return (pixels - means) / stds
