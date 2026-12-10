"""Mocked tests for Chronos2Backend's Chronos-3 paths."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

from sheaf.api.time_series import Frequency, OutputMode, TimeSeriesRequest
from sheaf.backends.chronos import Chronos2Backend


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[idx])

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _BoltPipeline:
    pass


class _Chronos2Pipeline:
    pass


class _Chronos3Pipeline:
    max_output_patches = 2
    model_output_patch_size = 2

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.model = types.SimpleNamespace(
            text_config=types.SimpleNamespace(text_version=1)
        )

    def predict_quantiles(
        self, inputs: list[Any], **kwargs: Any
    ) -> tuple[list[_FakeTensor], list[_FakeTensor]]:
        self.calls.append({"inputs": inputs, **kwargs})
        horizon = 1 if kwargs.get("aggregation") else kwargs["prediction_length"]
        levels = kwargs["quantile_levels"]
        qs, ms = [], []
        for item in inputs:
            rows = np.atleast_2d(item["target"]).shape[0]
            # quantile value == its level, so column selection is checkable;
            # variate v is offset by v so row selection is too
            q = np.tile(np.asarray(levels, dtype=np.float32), (rows, horizon, 1))
            m = np.full((rows, horizon), 0.5, dtype=np.float32)
            offset = np.arange(rows, dtype=np.float32)
            qs.append(_FakeTensor(q + offset[:, None, None]))
            ms.append(_FakeTensor(m + offset[:, None]))
        return qs, ms

    def predict_df(self, df: Any, **kwargs: Any) -> Any:
        import pandas as pd

        self.calls.append({"df": df, **kwargs})
        rows = []
        for item_id, item in df.groupby("item_id"):
            for step in range(kwargs["prediction_length"]):
                row = {"item_id": item_id, "timestamp": step, "predictions": 7.0}
                row.update({str(q): q for q in kwargs["quantile_levels"]})
                rows.append(row)
        return pd.DataFrame(rows)


@dataclass
class _Statement:
    sentence: str
    type: str
    episodes: tuple[tuple[int, int], ...] = ()
    period_steps: int | None = None
    lows: tuple[int, ...] = ()
    value_hints: tuple[float, ...] = ()
    floor: float | None = None
    ceiling: float | None = None


@dataclass
class _ItemTranslation:
    cutoff: Any
    statements: tuple[Any, ...] = ()


@dataclass
class _ForecastTexts:
    freq: str
    prediction_length: int
    text_version: int
    items: dict[str, Any]


def _fake_text_module() -> types.ModuleType:
    mod = types.ModuleType("chronos.chronos3.text")
    mod.Statement = _Statement  # type: ignore[attr-defined]
    mod.ItemTranslation = _ItemTranslation  # type: ignore[attr-defined]
    mod.ForecastTexts = _ForecastTexts  # type: ignore[attr-defined]
    return mod


def _loaded_backend(
    text_module: types.ModuleType | None = None,
) -> tuple[Chronos2Backend, _Chronos3Pipeline]:
    pipeline = _Chronos3Pipeline()

    chronos_mod = types.ModuleType("chronos")
    chronos_mod.BaseChronosPipeline = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *a, **k: pipeline
    )
    chronos_mod.ChronosBoltPipeline = _BoltPipeline  # type: ignore[attr-defined]
    chronos_mod.Chronos2Pipeline = _Chronos2Pipeline  # type: ignore[attr-defined]
    chronos_mod.Chronos3Pipeline = _Chronos3Pipeline  # type: ignore[attr-defined]

    torch_mod = types.ModuleType("torch")
    for name in ("float32", "float16", "bfloat16"):
        setattr(torch_mod, name, name)
    torch_mod.tensor = lambda x, dtype=None: np.asarray(x)  # type: ignore[attr-defined]

    backend = Chronos2Backend(model_id="amazon/chronos-3-tiny")
    patcher = patch.dict(
        sys.modules,
        {
            "chronos": chronos_mod,
            "chronos.chronos3": types.ModuleType("chronos.chronos3"),
            "chronos.chronos3.text": text_module or _fake_text_module(),
            "torch": torch_mod,
        },
    )
    patcher.start()
    backend.load()
    return backend, pipeline


def _req(**kwargs: Any) -> TimeSeriesRequest:
    return TimeSeriesRequest(
        model_name="chronos-3",
        history=[1.0, 2.0, 3.0, 4.0],
        horizon=3,
        frequency=Frequency.HOURLY,
        **kwargs,
    )


def teardown_function() -> None:
    patch.stopall()


def test_chronos3_uses_quantile_path_without_cross_learning() -> None:
    backend, pipeline = _loaded_backend()

    resp = backend.predict(_req())

    assert pipeline.calls[0]["cross_learning"] is False
    assert "num_samples" not in pipeline.calls[0]
    assert resp.mean == [0.5, 0.5, 0.5]
    assert resp.quantiles is None


def test_chronos3_batch_returns_each_requests_own_levels() -> None:
    backend, pipeline = _loaded_backend()

    a, b = backend.batch_predict(
        [
            _req(output_mode=OutputMode.QUANTILES, quantile_levels=[0.9, 0.1]),
            _req(output_mode=OutputMode.QUANTILES, quantile_levels=[0.25]),
        ]
    )

    assert pipeline.calls[0]["quantile_levels"] == [0.1, 0.25, 0.9]
    assert list(a.quantiles) == ["0.9", "0.1"]  # type: ignore[arg-type]
    assert np.allclose(a.quantiles["0.9"], 0.9)  # type: ignore[index]
    assert np.allclose(a.quantiles["0.1"], 0.1)  # type: ignore[index]
    assert list(b.quantiles) == ["0.25"]  # type: ignore[arg-type]
    assert np.allclose(b.quantiles["0.25"], 0.25)  # type: ignore[index]


def test_aggregation_is_grouped_and_returns_one_value() -> None:
    backend, pipeline = _loaded_backend()

    plain, peak, total = backend.batch_predict(
        [
            _req(),
            _req(aggregation="max", aggregation_indices=[0, 1]),
            _req(aggregation="sum"),
        ]
    )

    assert len(pipeline.calls) == 3
    assert pipeline.calls[1]["aggregation"] == "max"
    assert pipeline.calls[1]["aggregation_indices"] == [0, 1]
    assert pipeline.calls[2]["aggregation"] == "sum"
    assert len(plain.mean) == 3
    assert peak.mean == [0.5]
    assert total.mean == [0.5]


_PROMO = {
    "past_covariates": {"promo": [0.0, 1.0, 0.0, 1.0]},
    "future_covariates": {"promo": [1.0, 0.0, 0.0]},
}


def test_covariates_and_all_variates_reach_the_pipeline() -> None:
    backend, pipeline = _loaded_backend()

    resp = backend.predict(
        TimeSeriesRequest(
            model_name="m",
            history=[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
            target_index=1,
            horizon=3,
            frequency=Frequency.HOURLY,
            past_covariates={"promo": [0.0, 1.0, 0.0, 1.0], "temp": [5.0] * 4},
            future_covariates={"promo": [1.0, 0.0, 0.0]},
        )
    )

    (item,) = pipeline.calls[0]["inputs"]
    assert item["target"].tolist() == [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]
    assert set(item["past_covariates"]) == {"promo", "temp"}
    assert item["future_covariates"]["promo"].tolist() == [1.0, 0.0, 0.0]
    assert resp.mean == [1.5, 1.5, 1.5]  # variate 1's row


def test_batch_is_split_by_covariate_names_and_variate_count() -> None:
    backend, pipeline = _loaded_backend()

    out = backend.batch_predict(
        [
            _req(),
            _req(**_PROMO),
            _req(),
            _req(past_covariates={"promo": [0.0, 1.0, 0.0, 1.0]}),
        ]
    )

    # Chronos refuses a call whose inputs differ in covariate names
    assert [len(c["inputs"]) for c in pipeline.calls] == [2, 1, 1]
    assert "past_covariates" not in pipeline.calls[0]["inputs"][0]
    assert all(r.mean == [0.5, 0.5, 0.5] for r in out)


def test_statements_with_covariates_send_a_future_frame() -> None:
    pytest.importorskip("pandas")
    backend, pipeline = _loaded_backend()

    backend.predict(_req(statements=[_SHIFT], **_PROMO))

    call = pipeline.calls[0]
    assert call["df"]["promo"].tolist() == [0.0, 1.0, 0.0, 1.0]
    future = call["future_df"]
    assert future["promo"].tolist() == [1.0, 0.0, 0.0]
    # the future frame starts on the step after the history ends
    step = call["df"]["timestamp"].diff().iloc[-1]
    assert future["timestamp"].iloc[0] == call["df"]["timestamp"].iloc[-1] + step


def test_statements_reject_multivariate_history() -> None:
    backend, _ = _loaded_backend()

    with pytest.raises(ValueError, match="univariate"):
        backend.validate_request(
            TimeSeriesRequest(
                model_name="m",
                history=[[1.0, 2.0], [3.0, 4.0]],
                horizon=3,
                frequency=Frequency.HOURLY,
                statements=[_SHIFT],
            )
        )


def test_non_chronos23_rejects_covariates() -> None:
    backend, _ = _loaded_backend()
    backend._kind = "bolt"

    with pytest.raises(ValueError, match="Covariates are only supported"):
        backend.validate_request(_req(**_PROMO))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"past_covariates": {"promo": [1.0]}}, "one per history step"),
        ({"future_covariates": {"promo": [1.0, 0.0, 0.0]}}, "needs its past values"),
        (
            {
                "past_covariates": {"promo": [0.0] * 4},
                "future_covariates": {"promo": [1.0]},
            },
            "expected `horizon` = 3",
        ),
        ({"past_covariates": {}}, "at least 1"),
    ],
)
def test_covariate_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _req(**kwargs)


_SHIFT = {
    "sentence": "a lasting positive level shift, occurring 1 steps into the "
    "forecast window.",
    "type": "level_shift",
    "episodes": [(1, 2)],
}


def test_statements_are_forecast_per_request() -> None:
    pytest.importorskip("pandas")
    backend, pipeline = _loaded_backend()

    resp, other = backend.batch_predict(
        [
            _req(
                statements=[_SHIFT],
                output_mode=OutputMode.QUANTILES,
                quantile_levels=[0.9],
            ),
            _req(statements=[{**_SHIFT, "ceiling": 9.0}]),
        ]
    )

    call = pipeline.calls[0]
    assert call["cross_learning"] is False
    assert call["freq"] == "h"
    texts = call["text"]
    assert texts.prediction_length == 3
    assert texts.text_version == 1
    assert set(texts.items) == {"0", "1"}
    first = call["df"][call["df"]["item_id"] == "0"]
    assert texts.items["0"].cutoff == first["timestamp"].iloc[-1]
    assert texts.items["0"].statements[0].episodes == ((1, 2),)
    assert texts.items["1"].statements[0].ceiling == 9.0
    assert resp.mean == [7.0, 7.0, 7.0]
    assert resp.quantiles == {"0.9": [0.9, 0.9, 0.9]}
    assert other.quantiles is None


@pytest.mark.parametrize(
    ("statement", "match"),
    [
        ({**_SHIFT, "type": "vibes"}, "unknown statement type"),
        ({**_SHIFT, "episodes": [(3, 1)]}, "first step is after its last"),
        ({**_SHIFT, "floor": 2.0, "ceiling": 1.0}, "above ceiling"),
    ],
)
def test_invalid_statement_is_rejected_before_batching(
    statement: dict[str, Any], match: str
) -> None:
    # upstream's own Statement validation, so this needs the real library
    real_text = pytest.importorskip("chronos.chronos3.text")
    backend, _ = _loaded_backend(real_text)

    with pytest.raises(ValueError, match=match):
        backend.validate_request(_req(statements=[statement]))


def test_statements_horizon_limit() -> None:
    backend, _ = _loaded_backend()

    with pytest.raises(ValueError, match="at most 4"):
        backend.validate_request(
            TimeSeriesRequest(
                model_name="m",
                history=[1.0, 2.0],
                horizon=5,
                frequency=Frequency.HOURLY,
                statements=[_SHIFT],
            )
        )


def test_non_chronos3_rejects_aggregation() -> None:
    backend, _ = _loaded_backend()
    backend._kind = "bolt"

    with pytest.raises(ValueError, match="only supported by Chronos-3"):
        backend.predict(_req(aggregation="max"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"aggregation_indices": [0]},
        {"aggregation": "max", "aggregation_indices": [3]},
        {"aggregation": "max", "aggregation_indices": []},
        {"statements": []},
        {"statements": [_SHIFT], "aggregation": "sum"},
    ],
)
def test_request_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _req(**kwargs)
