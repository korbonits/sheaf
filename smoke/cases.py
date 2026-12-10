"""Live smoke cases: one real model load + one real predict per backend.

Each case names the extras a user would install, the backend and its smallest
usable model, a request, and a check on the response.  ``smoke/run.py`` runs a
case inside an environment installed the way a user installs it
(``pip install "sheaf-serve[extra]"``, no lockfile), which is the path unit
tests with mocked models never exercise.

Cases must run on a CPU-only CI runner without secrets.  Backends that cannot
(gated weights, GPU-only, multi-GB checkpoints) are listed in ``NOT_COVERED``
so the gap is explicit.
"""

from __future__ import annotations

import base64
import io
import math
import pathlib
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_REPO = pathlib.Path(__file__).resolve().parent.parent


@dataclass
class Case:
    extras: str
    backend: str
    kwargs: dict[str, Any]
    request: Callable[[], Any]
    check: Callable[[Any], None]
    # Extra requirement strings installed next to the extras.
    pip: list[str] = field(default_factory=list)
    python: str = "3.12"
    # Why this case is known to fail.  The run then passes while it fails and
    # fails once it starts passing, so a fix cannot go unnoticed.
    xfail: str | None = None


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------


def _png(width: int = 224, height: int = 224, shift: int = 0) -> str:
    """A checkerboard with a gradient: has edges, texture and colour."""
    import numpy as np
    from PIL import Image

    y, x = np.mgrid[0:height, 0:width]
    board = (((x + shift) // 16 + y // 16) % 2) * 160
    img = np.stack([board, (x * 255 // width), (y * 255 // height)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(img.astype("uint8")).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _wav() -> str:
    return base64.b64encode((_REPO / "examples" / "sample.wav").read_bytes()).decode()


def _f32(array: Any) -> str:
    import numpy as np

    return base64.b64encode(np.asarray(array, dtype=np.float32).tobytes()).decode()


def _bands(n_time: int, n_bands: int, height: int, width: int) -> Any:
    """Reflectance-like values with spatial structure, (n_time, n_bands, H, W)."""
    import numpy as np

    y, x = np.mgrid[0:height, 0:width]
    plane = 0.1 + 0.2 * (np.sin(x / 9) * np.cos(y / 13) + 1)
    scale = np.linspace(0.5, 1.5, n_bands)[None, :, None, None]
    return np.broadcast_to(plane, (n_time, n_bands, height, width)) * scale


def _history(n: int = 240) -> list[float]:
    return [100 + 20 * math.sin(2 * math.pi * t / 24) for t in range(n)]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _finite(values: Any) -> bool:
    import numpy as np

    arr = np.asarray(values, dtype=float)
    return bool(arr.size) and bool(np.isfinite(arr).all())


def _forecast(length: int) -> Callable[[Any], None]:
    def check(resp: Any) -> None:
        assert len(resp.mean) == length, f"mean has {len(resp.mean)} steps"
        assert _finite(resp.mean), "non-finite forecast"
        # a sine around 100 with amplitude 20: anything far outside is garbage
        assert all(0 < v < 300 for v in resp.mean), f"implausible: {resp.mean[:4]}"
        if resp.quantiles is not None:
            lo, hi = resp.quantiles["0.1"], resp.quantiles["0.9"]
            assert all(a <= b + 1e-3 for a, b in zip(lo, hi, strict=True)), "q10 > q90"

    return check


def _embeddings(n: int) -> Callable[[Any], None]:
    def check(resp: Any) -> None:
        assert len(resp.embeddings) == n, f"{len(resp.embeddings)} embeddings"
        assert all(len(e) == resp.dim for e in resp.embeddings), "dim mismatch"
        assert _finite(resp.embeddings), "non-finite embedding"

    return check


def _audio_out(resp: Any) -> None:
    raw = base64.b64decode(resp.audio_b64)
    assert raw[:4] == b"RIFF", "not a WAV"
    assert len(raw) > 4000, f"only {len(raw)} bytes of audio"


def _transcript(resp: Any) -> None:
    assert len(resp.text.strip()) > 10, f"transcript: {resp.text!r}"


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def _ts(**kwargs: Any) -> Callable[[], Any]:
    def build() -> Any:
        from sheaf.api.time_series import Frequency, OutputMode, TimeSeriesRequest

        return TimeSeriesRequest(
            model_name="smoke",
            history=_history(),
            horizon=kwargs.pop("horizon", 24),
            frequency=Frequency.HOURLY,
            output_mode=OutputMode.QUANTILES,
            quantile_levels=[0.1, 0.5, 0.9],
            **kwargs,
        )

    return build


def _req(module: str, cls: str, **kwargs: Any) -> Callable[[], Any]:
    def build() -> Any:
        import importlib

        model = getattr(importlib.import_module(f"sheaf.api.{module}"), cls)
        resolved = {k: v() if callable(v) else v for k, v in kwargs.items()}
        return model(model_name="smoke", **resolved)

    return build


def _check(fn: Callable[[Any], bool], what: str) -> Callable[[Any], None]:
    def check(resp: Any) -> None:
        assert fn(resp), what

    return check


_SHIFT = {
    "sentence": "a lasting positive level shift, occurring 12 steps into the "
    "forecast window, with a height about 2.0 of the context range.",
    "type": "level_shift",
    "episodes": [(12, 23)],
}


def _steered(resp: Any) -> None:
    _forecast(24)(resp)
    before, after = sum(resp.mean[:12]) / 12, sum(resp.mean[12:]) / 12
    # unsteered, the sine's second half averages below its first
    assert after > before + 20, f"statement had no effect: {before:.0f} → {after:.0f}"


# A flag that lifts the series by 40 wherever it is 1.  It must not be
# periodic: Chronos-2 then continues the period it sees in the history and
# ignores the future values.
_FLAG_PAST = [float(random.Random(i).random() < 0.25) for i in range(len(_history()))]
_FLAG_FUTURE = [1.0 if i in (2, 3, 9, 15, 16, 21) else 0.0 for i in range(24)]


def _ts_covariates() -> Any:
    from sheaf.api.time_series import Frequency, OutputMode, TimeSeriesRequest

    return TimeSeriesRequest(
        model_name="smoke",
        history=[v + 40 * f for v, f in zip(_history(), _FLAG_PAST, strict=True)],
        past_covariates={"flag": _FLAG_PAST},
        future_covariates={"flag": _FLAG_FUTURE},
        horizon=24,
        frequency=Frequency.HOURLY,
        output_mode=OutputMode.QUANTILES,
        quantile_levels=[0.1, 0.5, 0.9],
    )


def _follows_flag(resp: Any) -> None:
    _forecast(24)(resp)
    on = [v for v, f in zip(resp.mean, _FLAG_FUTURE, strict=True) if f]
    off = [v for v, f in zip(resp.mean, _FLAG_FUTURE, strict=True) if not f]
    lift = sum(on) / len(on) - sum(off) / len(off)
    # the sine alone moves the two groups apart by a few units at most
    assert lift > 20, f"future covariate had no effect: lift {lift:.0f}"


CASES: dict[str, Case] = {
    # --- time series ------------------------------------------------------
    "chronos-bolt": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-bolt-tiny"},
        _ts(),
        _forecast(24),
    ),
    "chronos-3": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-3-tiny"},
        _ts(),
        _forecast(24),
    ),
    "chronos-3-aggregation": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-3-tiny"},
        _ts(aggregation="max"),
        _forecast(1),
    ),
    "chronos-3-statements": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-3-tiny"},
        _ts(statements=[_SHIFT]),
        _steered,
    ),
    "chronos-3-covariates": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-3-tiny"},
        _ts_covariates,
        _follows_flag,
    ),
    "chronos-2-covariates": Case(
        "time-series",
        "chronos2",
        {"model_id": "amazon/chronos-2"},
        _ts_covariates,
        _follows_flag,
    ),
    "timesfm-2.5": Case(
        "time-series",
        "timesfm",
        {"model_id": "google/timesfm-2.5-200m-pytorch"},
        _ts(),
        _forecast(24),
    ),
    "moirai": Case(
        "moirai",
        "moirai",
        {"model_id": "Salesforce/moirai-1.1-R-small", "num_samples": 20},
        _ts(),
        _forecast(24),
    ),
    # Moirai accepts covariates but its forecast barely moves with them, so
    # this only checks that the request runs.
    "moirai-covariates": Case(
        "moirai",
        "moirai",
        {"model_id": "Salesforce/moirai-1.1-R-small", "num_samples": 20},
        _ts_covariates,
        _forecast(24),
    ),
    # --- audio ------------------------------------------------------------
    "whisper": Case(
        "audio",
        "whisper",
        {"model_size": "tiny"},
        _req("audio", "AudioRequest", audio_b64=_wav),
        _transcript,
    ),
    "faster-whisper": Case(
        "audio",
        "faster-whisper",
        {"model_size": "tiny"},
        _req("audio", "AudioRequest", audio_b64=_wav),
        _transcript,
    ),
    "kokoro": Case(
        "kokoro",
        "kokoro",
        {},
        _req("audio", "TTSRequest", text="Sheaf serves non-text models."),
        _audio_out,
    ),
    "bark": Case(
        "tts",
        "bark",
        {"model_name": "suno/bark-small"},
        _req("audio", "TTSRequest", text="Hello."),
        _audio_out,
    ),
    "musicgen": Case(
        "audio-generation",
        "musicgen",
        {"model_name": "facebook/musicgen-small"},
        _req(
            "audio_generation",
            "AudioGenerationRequest",
            prompt="a calm piano melody",
            duration_s=1.0,
        ),
        _audio_out,
    ),
    # --- vision -----------------------------------------------------------
    "open-clip": Case(
        "vision",
        "open-clip",
        {"model_name": "ViT-B-32", "pretrained": "openai"},
        _req("embedding", "EmbeddingRequest", images_b64=lambda: [_png(), _png()]),
        _embeddings(2),
    ),
    "dinov2": Case(
        "vision",
        "dinov2",
        {"model_name": "facebook/dinov2-small"},
        _req("embedding", "EmbeddingRequest", images_b64=lambda: [_png()]),
        _embeddings(1),
    ),
    "sam2": Case(
        "vision",
        "sam2",
        {"model_name": "facebook/sam2.1-hiera-tiny"},
        _req(
            "segmentation",
            "SegmentationRequest",
            image_b64=_png,
            point_coords=[[112.0, 112.0]],
            point_labels=[1],
        ),
        _check(
            lambda r: (
                len(r.masks_b64) >= 1
                and len(base64.b64decode(r.masks_b64[0])) == r.height * r.width
            ),
            "mask does not match the image size",
        ),
    ),
    "depth-anything": Case(
        "vision",
        "depth-anything",
        {"model_name": "depth-anything/Depth-Anything-V2-Small-hf"},
        _req("depth", "DepthRequest", image_b64=_png),
        _check(
            lambda r: len(base64.b64decode(r.depth_b64)) == 4 * r.height * r.width,
            "depth map does not match the image size",
        ),
    ),
    "detr": Case(
        "vision",
        "detr",
        {"model_name": "facebook/detr-resnet-50"},
        _req("detection", "DetectionRequest", image_b64=_png, threshold=0.0),
        _check(
            lambda r: (
                len(r.boxes) == len(r.scores) == len(r.labels) and len(r.boxes) > 0
            ),
            "no detections at threshold 0",
        ),
    ),
    "vitpose": Case(
        "pose",
        "vitpose",
        {"model_name": "usyd-community/vitpose-base-simple"},
        _req("pose", "PoseRequest", image_b64=_png, threshold=0.0),
        _check(
            lambda r: len(r.poses) == 1 and len(r.keypoint_names) == 17,
            "expected one pose with 17 COCO keypoints",
        ),
    ),
    "raft": Case(
        "optical-flow",
        "raft",
        {"model_name": "raft_small"},
        _req(
            "optical_flow",
            "OpticalFlowRequest",
            frame1_b64=_png,
            frame2_b64=lambda: _png(shift=8),
        ),
        _check(
            lambda r: len(base64.b64decode(r.flow_b64)) == 2 * 4 * r.height * r.width,
            "flow field does not match the frame size",
        ),
    ),
    "videomae": Case(
        "video",
        "videomae",
        {"model_name": "MCG-NJU/videomae-base"},
        _req(
            "video",
            "VideoRequest",
            frames_b64=lambda: [_png(shift=2 * i) for i in range(16)],
        ),
        _check(
            lambda r: r.embedding is not None and len(r.embedding) == r.dim,
            "no embedding",
        ),
    ),
    # --- science ----------------------------------------------------------
    "nucleotide-transformer": Case(
        "genomics",
        "nucleotide_transformer",
        {},
        _req("genomic", "GenomicRequest", sequences=["ATGCGTACGTTAGCATGCGTACGTTAGC"]),
        _embeddings(1),
    ),
    "molformer": Case(
        "small-molecule",
        "molformer",
        {},
        _req("small_molecule", "SmallMoleculeRequest", smiles=["CCO", "c1ccccc1"]),
        _embeddings(2),
    ),
    "mace": Case(
        "materials",
        "mace",
        {"model": "small"},
        _req(
            "materials",
            "MaterialsRequest",
            atomic_numbers=[8, 1, 1],
            positions_b64=lambda: _f32(
                [[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]]
            ),
        ),
        _check(
            lambda r: r.n_atoms == 3 and math.isfinite(r.energy) and r.energy < 0,
            "water energy should be finite and negative",
        ),
    ),
    "prithvi": Case(
        "earth-observation",
        "prithvi",
        {"model_name": "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"},
        _req(
            "satellite",
            "SatelliteRequest",
            pixels_b64=lambda: _f32(_bands(1, 6, 224, 224)),
            n_time=1,
            n_bands=6,
            height=224,
            width=224,
            band_names=["blue", "green", "red", "nir08", "swir16", "swir22"],
        ),
        _check(lambda r: r.dim == 1024 and _finite(r.embedding), "bad"),
    ),
    "pointnet": Case(
        "lidar",
        "pointnet",
        {},
        _req(
            "point_cloud",
            "PointCloudRequest",
            points_b64=lambda: _f32(
                [[math.sin(i), math.cos(i), i / 256] for i in range(256)]
            ),
            n_points=256,
        ),
        _check(
            lambda r: r.embedding is not None or r.scores is not None, "empty response"
        ),
    ),
}

# Backends with no live case, and why.  Keep this honest: a backend that
# belongs here is one nobody has proof still works.
NOT_COVERED: dict[str, str] = {
    "tabpfn": "needs a TABPFN_TOKEN secret",
    "esm3": "gated weights (EvolutionaryScale licence on the HF Hub)",
    "esmc": "default model is 6B parameters; esm is a git-only install",
    "esmfold2": "GPU only",
    "flux": "GPU only, gated weights",
    "sdxl": "GPU only, ~7 GB of weights",
    "graphcast": "needs a multi-GB checkpoint supplied by the user",
    "imagebind": "git-only install, 4.5 GB checkpoint",
}
