"""TimesFM backend for time series forecasting.

Requires: pip install "sheaf-serve[time-series]"  (timesfm >= 3.0)

Two model families, selected by ``model_id``:
- TimesFM 2.5: google/timesfm-2.5-200m-pytorch (default; Apache-2.0, runs on CPU)
- TimesFM 3.0: google/timesfm-3.0-pytorch (non-commercial licence)

Key differences from Chronos:
- horizon_len is fixed at load time; longer requests are rejected
- quantiles are always computed at 9 levels (0.1..0.9); we select or
  interpolate at response time
- the device is chosen by timesfm: CUDA when available, else CPU
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from sheaf.api.base import BaseRequest, BaseResponse, ModelType
from sheaf.api.time_series import (
    OutputMode,
    TimeSeriesRequest,
    TimeSeriesResponse,
)
from sheaf.backends.base import ModelBackend
from sheaf.registry import register_backend

# TimesFM outputs 9 quantiles at these fixed levels
_TIMESFM_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@register_backend("timesfm")
class TimesFMBackend(ModelBackend):
    """ModelBackend for Google TimesFM 2.5 and 3.0.

    Args:
        model_id: HuggingFace model ID. "google/timesfm-2.5-200m-pytorch"
            (default) or "google/timesfm-3.0-pytorch".
        horizon_len: Max forecast horizon; requests beyond it get a 422.
        context_len: Most recent history steps the model reads (TimesFM 2.5
            pads every series to this length, so it sets the compute cost).
        per_core_batch_size: Batch size per device.
    """

    def __init__(
        self,
        model_id: str = "google/timesfm-2.5-200m-pytorch",
        horizon_len: int = 128,
        context_len: int = 1024,
        per_core_batch_size: int = 32,
    ) -> None:
        self._model_id = model_id
        self._horizon_len = horizon_len
        self._context_len = context_len
        self._per_core_batch_size = per_core_batch_size
        self._model: Any = None
        self._is_v3 = "timesfm-3" in model_id

    @property
    def model_type(self) -> str:
        return ModelType.TIME_SERIES

    def load(self) -> None:
        try:
            import timesfm  # ty: ignore[unresolved-import]
        except ImportError as e:
            raise ImportError(
                "timesfm is required for the TimesFM backend. "
                "Install it with: pip install 'sheaf-serve[time-series]'"
            ) from e

        if self._is_v3:
            self._model = timesfm.TimesFM3Forecaster.from_pretrained(
                self._model_id,
                per_core_batch_size=self._per_core_batch_size,
            )
            return

        self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self._model_id)
        self._model.compile(
            timesfm.ForecastConfig(
                max_context=self._context_len,
                max_horizon=self._horizon_len,
                per_core_batch_size=self._per_core_batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
        )

    def predict(self, request: BaseRequest) -> BaseResponse:
        if not isinstance(request, TimeSeriesRequest):
            raise TypeError(f"Expected TimeSeriesRequest, got {type(request)}")
        return self._run([request])[0]

    def batch_predict(self, requests: list[BaseRequest]) -> list[BaseResponse]:
        ts_requests = [r for r in requests if isinstance(r, TimeSeriesRequest)]
        if len(ts_requests) != len(requests):
            raise TypeError("All requests must be TimeSeriesRequest for TimesFMBackend")
        return cast("list[BaseResponse]", self._run(ts_requests))

    def validate_request(self, request: BaseRequest) -> None:
        if not isinstance(request, TimeSeriesRequest):
            return
        if request.aggregation is not None or request.statements is not None:
            raise ValueError(
                "`aggregation` and `statements` are only supported by "
                "Chronos-3, not TimesFM."
            )
        if request.has_covariates:
            # timesfm's covariate support is a ridge regression fitted outside
            # the model (needs jax), not model conditioning.
            raise ValueError(
                "Covariates are not supported by the TimesFM backend; use "
                "Chronos-2, Chronos-3 or Moirai."
            )
        if request.horizon > self._horizon_len:
            raise ValueError(
                f"Requested horizon {request.horizon} exceeds model's "
                f"horizon_len={self._horizon_len}. "
                f"Reinitialize with a larger horizon_len."
            )

    def _run(self, requests: list[TimeSeriesRequest]) -> list[TimeSeriesResponse]:
        if self._model is None:
            raise RuntimeError("Backend not loaded. Call load() first.")

        for req in requests:
            self.validate_request(req)

        contexts = [np.array(r.target_history, dtype=np.float32) for r in requests]
        # One call at the longest horizon; each response is truncated to its own.
        horizon = max(r.horizon for r in requests)

        if self._is_v3:
            outputs = list(
                self._model.predict_batch(
                    [c[-self._context_len :] for c in contexts],
                    horizon,
                    return_quantiles=True,
                )
            )
            # forecast: [horizon] (median); quantiles: [horizon, 9]
            return [
                self._build_response(req, out.forecast, out.quantiles)
                for req, out in zip(requests, outputs, strict=True)
            ]

        # point: [batch, horizon]; quantile_preds: [batch, horizon, 10] where
        # index 0 is the mean and 1..9 are the quantile levels.
        point, quantile_preds = self._model.forecast(horizon=horizon, inputs=contexts)
        return [
            self._build_response(req, point[i], quantile_preds[i][:, 1:])
            for i, req in enumerate(requests)
        ]

    def _build_response(
        self,
        req: TimeSeriesRequest,
        point: np.ndarray,
        quantile_preds: np.ndarray,
    ) -> TimeSeriesResponse:
        h = req.horizon
        # Truncate to requested horizon
        mean = point[:h].tolist()

        quantiles = None
        if req.output_mode == OutputMode.QUANTILES:
            # quantile_preds: [horizon_len, 9] — select requested levels
            quantiles = {}
            for q in req.quantile_levels:
                if q in _TIMESFM_QUANTILE_LEVELS:
                    idx = _TIMESFM_QUANTILE_LEVELS.index(q)
                    quantiles[str(q)] = quantile_preds[:h, idx].tolist()
                else:
                    # Interpolate between nearest available quantiles
                    lower = max(lv for lv in _TIMESFM_QUANTILE_LEVELS if lv <= q)
                    upper = min(u for u in _TIMESFM_QUANTILE_LEVELS if u >= q)
                    lo_idx = _TIMESFM_QUANTILE_LEVELS.index(lower)
                    hi_idx = _TIMESFM_QUANTILE_LEVELS.index(upper)
                    weight = (q - lower) / (upper - lower) if upper != lower else 0.0
                    interp = (1 - weight) * quantile_preds[
                        :h, lo_idx
                    ] + weight * quantile_preds[:h, hi_idx]
                    quantiles[str(q)] = interp.tolist()

        return TimeSeriesResponse(
            request_id=req.request_id,
            model_name=req.model_name,
            horizon=req.horizon,
            frequency=req.frequency.value,
            mean=mean,
            quantiles=quantiles,
        )
