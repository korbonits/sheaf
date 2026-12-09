"""Tests for PrithviBackend — mocked, no torch / timm / Hub access required."""

from __future__ import annotations

import base64
import builtins
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sheaf.api.satellite import SatelliteRequest, SatelliteResponse
from sheaf.backends.prithvi import PrithviBackend

_N_TIME = 2
_N_BANDS = 6
_H, _W = 16, 16
_DIM = 8
_BAND_NAMES = ["blue", "green", "red", "nir08", "swir16", "swir22"]
_MODEL = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"

# Stands in for the prithvi_mae.py a model repo ships; load() executes it.
_FAKE_MAE = """
class PrithviMAE:
    def __init__(self, **cfg):
        self.cfg = cfg

    def load_state_dict(self, state, strict=True):
        self.state, self.strict = state, strict

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaled = True
"""


class FakeTensor:
    def __init__(self, data: Any) -> None:
        self._data = np.asarray(data, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def __getitem__(self, key: Any) -> FakeTensor:
        return FakeTensor(self._data[key])

    def mean(self, dim: int) -> FakeTensor:
        return FakeTensor(self._data.mean(axis=dim))

    def cpu(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        return self

    def tolist(self) -> list:
        return self._data.tolist()

    def unsqueeze(self, dim: int) -> FakeTensor:
        return FakeTensor(np.expand_dims(self._data, axis=dim))

    def to(self, device: str) -> FakeTensor:  # noqa: ARG002
        return self


class _NoGrad:
    def __enter__(self) -> _NoGrad:
        return self

    def __exit__(self, *_: object) -> None:
        pass


def _torch_mod(state: dict[str, Any] | None = None) -> ModuleType:
    mod = ModuleType("torch")
    mod.no_grad = _NoGrad  # type: ignore[attr-defined]
    mod.from_numpy = FakeTensor  # type: ignore[attr-defined]
    mod.load = MagicMock(return_value=state or {})  # type: ignore[attr-defined]
    return mod


def _hub_mod(tmp_path: Path, files: list[str], cfg: dict[str, Any]) -> ModuleType:
    (tmp_path / "config.json").write_text(json.dumps({"pretrained_cfg": cfg}))
    (tmp_path / "prithvi_mae.py").write_text(_FAKE_MAE)
    mod = ModuleType("huggingface_hub")
    mod.list_repo_files = MagicMock(return_value=files)  # type: ignore[attr-defined]
    mod.hf_hub_download = MagicMock(  # type: ignore[attr-defined]
        side_effect=lambda repo, filename, revision=None: str(tmp_path / filename)
    )
    return mod


def _load(
    tmp_path: Path,
    *,
    files: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[PrithviBackend, ModuleType, ModuleType]:
    if cfg is None:
        cfg = {"embed_dim": _DIM, "mean": [0.5] * _N_BANDS, "std": [0.1] * _N_BANDS}
    hub = _hub_mod(tmp_path, files or ["config.json", "Prithvi_EO_V2_300M.pt"], cfg)
    torch = _torch_mod(state)
    backend = PrithviBackend(model_name=_MODEL, **kwargs)
    with patch.dict(sys.modules, {"huggingface_hub": hub, "torch": torch}):
        backend.load()
    return backend, hub, torch


def _with_model(backend: PrithviBackend, hidden: np.ndarray) -> MagicMock:
    model = MagicMock()
    # forward_features returns one tensor per encoder layer
    model.forward_features.return_value = [
        FakeTensor(np.zeros_like(hidden)),
        FakeTensor(hidden),
    ]
    backend._model = model
    return model


def _request(value: float = 0.0, **kwargs: Any) -> SatelliteRequest:
    kwargs.setdefault("n_time", _N_TIME)
    kwargs.setdefault("n_bands", _N_BANDS)
    kwargs.setdefault("normalize", False)
    pixels = np.full((kwargs["n_time"], kwargs["n_bands"], _H, _W), value, np.float32)
    return SatelliteRequest(
        model_name="prithvi",
        pixels_b64=base64.b64encode(pixels.tobytes()).decode(),
        height=_H,
        width=_W,
        band_names=_BAND_NAMES[: kwargs["n_bands"]],
        **kwargs,
    )


def _predict(backend: PrithviBackend, request: SatelliteRequest) -> SatelliteResponse:
    with patch.dict(sys.modules, {"torch": _torch_mod()}):
        resp = backend.predict(request)
    assert isinstance(resp, SatelliteResponse)
    return resp


# ---------------------------------------------------------------------------
# load()
# ---------------------------------------------------------------------------


def test_load_raises_on_missing_deps() -> None:
    real_import = builtins.__import__

    def _raise(name: str, *a: Any, **kw: Any) -> Any:
        if name == "huggingface_hub":
            raise ModuleNotFoundError("No module named 'huggingface_hub'")
        return real_import(name, *a, **kw)

    with (
        patch.dict(sys.modules, {"torch": _torch_mod()}),
        patch("builtins.__import__", side_effect=_raise),
        pytest.raises(ImportError, match="sheaf-serve\\[earth-observation\\]"),
    ):
        PrithviBackend().load()


def test_load_builds_model_from_repo_code_and_config(tmp_path: Path) -> None:
    cfg = {"embed_dim": _DIM, "num_frames": 4, "mean": [1.0], "std": [2.0]}
    state = {"encoder.w": 1, "encoder.pos_embed": 2, "decoder.decoder_pos_embed": 3}
    backend, hub, torch = _load(
        tmp_path, cfg=cfg, state=state, device="cuda", revision="abc123"
    )

    model = backend._model
    assert type(model).__name__ == "PrithviMAE"
    assert model.cfg == cfg
    # stored position embeddings are dropped; the model recomputes them
    assert model.state == {"encoder.w": 1}
    assert model.strict is False
    assert model.device == "cuda"
    assert model.evaled is True
    assert (backend._mean, backend._std) == ([1.0], [2.0])
    assert torch.load.call_args.kwargs["weights_only"] is True  # type: ignore[attr-defined]
    for call in hub.hf_hub_download.call_args_list:  # type: ignore[attr-defined]
        assert call.args[0] == _MODEL
        assert call.kwargs["revision"] == "abc123"


def test_load_picks_current_checkpoint_when_repo_has_two(tmp_path: Path) -> None:
    _, hub, _ = _load(
        tmp_path, files=["Prithvi_EO_V1_100M.pt", "Prithvi_100M.pt", "config.json"]
    )

    fetched = [c.args[1] for c in hub.hf_hub_download.call_args_list]  # type: ignore[attr-defined]
    assert "Prithvi_EO_V1_100M.pt" in fetched
    assert "Prithvi_100M.pt" not in fetched


def test_load_fails_without_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="No .pt checkpoint"):
        _load(tmp_path, files=["config.json"])


# ---------------------------------------------------------------------------
# predict()
# ---------------------------------------------------------------------------


def test_predict_rejects_wrong_type(tmp_path: Path) -> None:
    from sheaf.api.embedding import EmbeddingRequest

    backend, _, _ = _load(tmp_path)
    with pytest.raises(TypeError, match="SatelliteRequest"):
        backend.predict(EmbeddingRequest(model_name="x", texts=["hello"]))


def test_predict_feeds_bands_first_and_pools_patch_tokens(tmp_path: Path) -> None:
    backend, _, _ = _load(tmp_path)
    hidden = np.ones((1, 5, _DIM), dtype=np.float32)
    hidden[0, 0, :] = 99.0  # CLS, excluded from the mean
    model = _with_model(backend, hidden)

    resp = _predict(backend, _request(n_time=3))

    (pixels,), _ = model.forward_features.call_args
    assert pixels.shape == (1, _N_BANDS, 3, _H, _W)
    assert resp.embedding == pytest.approx([1.0] * _DIM)
    assert resp.dim == _DIM
    assert resp.n_time == 3


def test_predict_cls_pooling_takes_first_token(tmp_path: Path) -> None:
    backend, _, _ = _load(tmp_path)
    hidden = np.zeros((1, 5, _DIM), dtype=np.float32)
    hidden[0, 0, :] = 2.0
    _with_model(backend, hidden)

    resp = _predict(backend, _request(pooling="cls"))

    assert resp.embedding == pytest.approx([2.0] * _DIM)


@pytest.mark.parametrize(("normalize", "expected"), [(True, 2.0), (False, 0.7)])
def test_predict_normalization(
    tmp_path: Path, normalize: bool, expected: float
) -> None:
    backend, _, _ = _load(tmp_path)  # mean 0.5, std 0.1
    model = _with_model(backend, np.ones((1, 5, _DIM), dtype=np.float32))

    _predict(backend, _request(0.7, normalize=normalize))

    (pixels,), _ = model.forward_features.call_args
    assert pixels._data.mean() == pytest.approx(expected, abs=1e-4)


def test_normalize_with_other_band_count_is_rejected(tmp_path: Path) -> None:
    backend, _, _ = _load(tmp_path)

    with pytest.raises(ValueError, match="needs 6 bands"):
        backend.validate_request(_request(n_bands=3, normalize=True))
    backend.validate_request(_request(n_bands=3, normalize=False))


def test_batch_predict_runs_independently(tmp_path: Path) -> None:
    backend, _, _ = _load(tmp_path)
    model = _with_model(backend, np.ones((1, 5, _DIM), dtype=np.float32))

    with patch.dict(sys.modules, {"torch": _torch_mod()}):
        responses = backend.batch_predict([_request(), _request()])

    assert len(responses) == 2
    assert model.forward_features.call_count == 2
