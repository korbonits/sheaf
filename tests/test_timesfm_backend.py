"""Mocked tests for TimesFMBackend (timesfm >= 3.0 API)."""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from sheaf.api.time_series import Frequency, OutputMode, TimeSeriesRequest
from sheaf.backends.timesfm import TimesFMBackend

_LEVELS = np.arange(1, 10, dtype=np.float32) / 10


class _Model25:
    def __init__(self) -> None:
        self.config: Any = None
        self.calls: list[tuple[int, int]] = []

    def compile(self, config: Any) -> None:
        self.config = config

    def forecast(
        self, horizon: int, inputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append((horizon, len(inputs)))
        steps = np.arange(horizon, dtype=np.float32)
        point = np.tile(steps, (len(inputs), 1))
        # index 0 is the mean, 1..9 the quantile levels (value == level)
        q = np.tile(np.concatenate([[-1.0], _LEVELS]), (len(inputs), horizon, 1))
        return point, q


class _Out:
    def __init__(self, horizon: int) -> None:
        self.forecast = np.arange(horizon, dtype=np.float32)
        self.quantiles = np.tile(_LEVELS, (horizon, 1))


class _Model3:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def predict_batch(
        self, contexts: list[np.ndarray], horizon: int, **kwargs: Any
    ) -> Any:
        assert kwargs == {"return_quantiles": True}
        self.calls.append((horizon, len(contexts)))
        return iter([_Out(horizon) for _ in contexts])


def _loaded(model_id: str) -> tuple[TimesFMBackend, Any]:
    model: Any = _Model3() if "timesfm-3" in model_id else _Model25()
    mod = types.ModuleType("timesfm")
    hub = types.SimpleNamespace(from_pretrained=lambda *a, **k: model)
    mod.TimesFM_2p5_200M_torch = hub  # type: ignore[attr-defined]
    mod.TimesFM3Forecaster = hub  # type: ignore[attr-defined]
    mod.ForecastConfig = lambda **k: k  # type: ignore[attr-defined]
    backend = TimesFMBackend(model_id=model_id, horizon_len=64)
    with patch.dict(sys.modules, {"timesfm": mod}):
        backend.load()
    return backend, model


def _req(horizon: int, **kwargs: Any) -> TimeSeriesRequest:
    return TimeSeriesRequest(
        model_name="tfm",
        history=[1.0, 2.0, 3.0, 4.0],
        horizon=horizon,
        frequency=Frequency.HOURLY,
        **kwargs,
    )


@pytest.mark.parametrize(
    "model_id", ["google/timesfm-2.5-200m-pytorch", "google/timesfm-3.0-pytorch"]
)
def test_batch_runs_once_and_truncates_per_request(model_id: str) -> None:
    backend, model = _loaded(model_id)

    long, short = backend.batch_predict(
        [
            _req(5, output_mode=OutputMode.QUANTILES, quantile_levels=[0.9, 0.25]),
            _req(2),
        ]
    )

    assert model.calls == [(5, 2)]
    assert long.mean == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert short.mean == [0.0, 1.0]
    assert short.quantiles is None
    assert np.allclose(long.quantiles["0.9"], 0.9)  # type: ignore[index]
    assert np.allclose(long.quantiles["0.25"], 0.25)  # type: ignore[index]


def test_v25_compiles_with_configured_limits() -> None:
    _, model = _loaded("google/timesfm-2.5-200m-pytorch")

    assert model.config["max_horizon"] == 64
    assert model.config["max_context"] == 1024


def test_validate_request_rejects_long_horizon_and_chronos3_fields() -> None:
    backend, _ = _loaded("google/timesfm-2.5-200m-pytorch")

    with pytest.raises(ValueError, match="exceeds"):
        backend.validate_request(_req(65))
    with pytest.raises(ValueError, match="Chronos-3"):
        backend.validate_request(_req(4, aggregation="max"))
    with pytest.raises(ValueError, match="Covariates are not supported"):
        backend.validate_request(_req(4, past_covariates={"promo": [0.0] * 4}))
