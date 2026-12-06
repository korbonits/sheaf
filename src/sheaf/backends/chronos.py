"""Chronos backend for time series forecasting.

Requires: pip install "sheaf-serve[time-series]"

Supports four model families with different inference patterns:
- ChronosBoltPipeline: returns quantiles directly [batch, 9, horizon]
  Models: amazon/chronos-bolt-{tiny,mini,small,base}
- Chronos3Pipeline: predict_quantiles at arbitrary levels, plus aggregate
  forecasts and text steering
  Models: amazon/chronos-3-{tiny,mini,small,base,large}
- Chronos2Pipeline: predict_quantiles at arbitrary levels
  Models: amazon/chronos-2
- ChronosPipeline: returns samples [batch, num_samples, horizon]
  Models: amazon/chronos-t5-{tiny,mini,small,base,large}
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from sheaf.api.base import BaseRequest, BaseResponse, ModelType
from sheaf.api.time_series import (
    Frequency,
    OutputMode,
    TimeSeriesRequest,
    TimeSeriesResponse,
)
from sheaf.backends.base import ModelBackend
from sheaf.registry import register_backend

if TYPE_CHECKING:
    from datetime import datetime

# Fixed quantile levels output by all official Chronos-Bolt models
_BOLT_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

_WEEKDAYS = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]


def _pandas_freq(req: TimeSeriesRequest) -> str:
    """Pandas offset alias under which `history_end` is a valid timestamp."""
    end = cast("Any", req.history_end)
    if req.frequency == Frequency.WEEKLY:
        return f"W-{_WEEKDAYS[end.weekday()]}"
    if req.frequency == Frequency.MONTHLY:
        return "MS" if end.day == 1 else "ME"
    return {Frequency.HOURLY: "h", Frequency.DAILY: "D"}.get(
        req.frequency, req.frequency.value
    )


@register_backend("chronos2")
class Chronos2Backend(ModelBackend):
    """ModelBackend for Chronos-Bolt, Chronos-2, Chronos-3 and Chronos-T5 models.

    Args:
        model_id: HuggingFace model ID.
            Bolt (fast, CPU-friendly): "amazon/chronos-bolt-tiny" through "...-base"
            Chronos-3: "amazon/chronos-3-tiny" through "...-large"
            Chronos-2: "amazon/chronos-2"
            Chronos-T5 (sampling): "amazon/chronos-t5-tiny" through "...-large"
        device_map: "cpu", "cuda", "mps", or "auto"
        torch_dtype: "bfloat16" or "float32". Use "float32" on CPU.
        num_samples: Samples to draw (Chronos-T5 only).
        translator_model_id: Amazon Bedrock model ID or inference profile that
            rewrites `TimeSeriesRequest.text` into statements Chronos-3 reads,
            e.g. "us.anthropic.claude-haiku-5-5". Chronos-3 only; one LLM call
            per text request. Needs `sheaf-serve[chronos-text]` and AWS
            credentials. Without it, requests that set `text` are rejected.
        translator_region: Bedrock region (default: boto3's configured region).
    """

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-tiny",
        device_map: str = "cpu",
        torch_dtype: str = "float32",
        num_samples: int = 20,
        translator_model_id: str | None = None,
        translator_region: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._device_map = device_map
        self._torch_dtype = torch_dtype
        self._default_num_samples = num_samples
        self._translator_model_id = translator_model_id
        self._translator_region = translator_region
        self._pipeline: Any = None
        self._translator: Any = None
        # "bolt" | "chronos3" | "chronos2" | "samples"
        self._kind: str = "samples"

    @property
    def model_type(self) -> str:
        return ModelType.TIME_SERIES

    def load(self) -> None:
        try:
            import torch  # ty: ignore[unresolved-import]
            from chronos import (  # ty: ignore[unresolved-import]
                BaseChronosPipeline,
                Chronos2Pipeline,
                Chronos3Pipeline,
                ChronosBoltPipeline,
            )
        except ImportError as e:
            raise ImportError(
                "chronos-forecasting is required for the Chronos2 backend. "
                "Install it with: pip install 'sheaf-serve[time-series]'"
            ) from e

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float16": torch.float16,
        }
        torch_dtype = dtype_map.get(self._torch_dtype, torch.float32)

        self._pipeline = BaseChronosPipeline.from_pretrained(
            self._model_id,
            device_map=self._device_map,
            dtype=torch_dtype,
        )
        if isinstance(self._pipeline, ChronosBoltPipeline):
            self._kind = "bolt"
        elif isinstance(self._pipeline, Chronos3Pipeline):
            self._kind = "chronos3"
        elif isinstance(self._pipeline, Chronos2Pipeline):
            self._kind = "chronos2"
        else:
            self._kind = "samples"

        if self._translator_model_id is not None:
            if self._kind != "chronos3":
                raise ValueError(
                    "translator_model_id is only supported for Chronos-3 models, "
                    f"not {self._model_id}."
                )
            try:
                from chronos.chronos3.text import (  # ty: ignore[unresolved-import]
                    BedrockTranslator,
                )

                self._translator = BedrockTranslator(
                    self._translator_model_id,
                    region_name=self._translator_region,
                    context_length=self._pipeline.model_context_length,
                    text_version=self._pipeline.model.text_config.text_version,
                )
            except ImportError as e:
                raise ImportError(
                    "Text steering needs boto3. "
                    "Install it with: pip install 'sheaf-serve[chronos-text]'"
                ) from e

    def predict(self, request: BaseRequest) -> BaseResponse:
        if not isinstance(request, TimeSeriesRequest):
            raise TypeError(f"Expected TimeSeriesRequest, got {type(request)}")
        return self._run([request])[0]

    def batch_predict(self, requests: list[BaseRequest]) -> list[BaseResponse]:
        ts_requests = [r for r in requests if isinstance(r, TimeSeriesRequest)]
        if len(ts_requests) != len(requests):
            raise TypeError(
                "All requests must be TimeSeriesRequest for Chronos2Backend"
            )
        return cast("list[BaseResponse]", self._run(ts_requests))

    def validate_request(self, request: BaseRequest) -> None:
        if not isinstance(request, TimeSeriesRequest):
            return
        if request.aggregation is None and request.text is None:
            return
        if self._kind != "chronos3":
            raise ValueError(
                "`aggregation` and `text` are only supported by Chronos-3 "
                f"models, not {self._model_id}."
            )
        if request.text is None:
            return
        if self._translator is None:
            raise ValueError(
                "This deployment has no text translator; set "
                "`translator_model_id` in backend_kwargs to accept `text`."
            )
        end = cast("datetime", request.history_end)
        if request.frequency == Frequency.MONTHLY and end.day not in (
            1,
            calendar.monthrange(end.year, end.month)[1],
        ):
            raise ValueError(
                "With monthly frequency, `history_end` must be the first or "
                f"last day of a month, got {end.date()}."
            )

    def _run(self, requests: list[TimeSeriesRequest]) -> list[TimeSeriesResponse]:
        if self._pipeline is None:
            raise RuntimeError("Backend not loaded. Call load() first.")

        for r in requests:
            self.validate_request(r)

        # Each pipeline call takes one horizon / aggregation / frequency, so a
        # mixed Ray Serve batch is split into homogeneous groups.
        groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for i, r in enumerate(requests):
            key: tuple[Any, ...] = (r.horizon,)
            if r.text is not None:
                key += ("text", _pandas_freq(r))
            elif r.aggregation is not None:
                key += (r.aggregation, tuple(r.aggregation_indices or ()))
            groups[key].append(i)

        responses: list[TimeSeriesResponse | None] = [None] * len(requests)
        for indices in groups.values():
            group = [requests[i] for i in indices]
            if group[0].text is not None:
                out = self._run_text(group)
            elif self._kind in ("chronos3", "chronos2"):
                out = self._run_quantile(group)
            else:
                out = self._run_legacy(group)
            for i, resp in zip(indices, out, strict=True):
                responses[i] = resp
        return cast("list[TimeSeriesResponse]", responses)

    def _run_legacy(
        self, requests: list[TimeSeriesRequest]
    ) -> list[TimeSeriesResponse]:
        import torch  # ty: ignore[unresolved-import]

        contexts = [
            torch.tensor(r.target_history, dtype=torch.float32) for r in requests
        ]
        horizon = requests[0].horizon

        if self._kind == "bolt":
            # Returns [batch, num_quantiles=9, horizon]
            forecast = self._pipeline.predict(
                inputs=contexts,
                prediction_length=horizon,
            )
            forecast_np: np.ndarray = forecast.numpy()
            return [
                self._build_bolt_response(req, forecast_np[i])
                for i, req in enumerate(requests)
            ]
        # Returns list of [num_samples, horizon] tensors
        forecasts = self._pipeline.predict(
            inputs=contexts,
            prediction_length=horizon,
            num_samples=requests[0].num_samples,
        )
        return [
            self._build_sample_response(req, forecasts[i].numpy())
            for i, req in enumerate(requests)
        ]

    def _run_quantile(
        self, requests: list[TimeSeriesRequest]
    ) -> list[TimeSeriesResponse]:
        import torch  # ty: ignore[unresolved-import]

        contexts = [
            torch.tensor(r.target_history, dtype=torch.float32) for r in requests
        ]
        first = requests[0]
        levels = sorted({q for r in requests for q in r.quantile_levels})
        kwargs: dict[str, Any] = {}
        if first.aggregation is not None:
            kwargs["aggregation"] = first.aggregation
            kwargs["aggregation_indices"] = first.aggregation_indices
        # cross_learning defaults to True on Chronos-3: forecasts would then
        # depend on whichever other requests share the Ray Serve batch
        # window, which also makes cached responses non-reproducible.
        quantiles, medians = self._pipeline.predict_quantiles(
            contexts,
            prediction_length=first.horizon,
            quantile_levels=levels,
            cross_learning=False,
            **kwargs,
        )
        return [
            self._build_quantile_response(
                req,
                levels,
                quantiles[i][0].float().cpu().numpy(),
                medians[i][0].float().cpu().numpy(),
            )
            for i, req in enumerate(requests)
        ]

    def _run_text(self, requests: list[TimeSeriesRequest]) -> list[TimeSeriesResponse]:
        import pandas as pd  # ty: ignore[unresolved-import]

        first = requests[0]
        freq = _pandas_freq(first)
        frames = []
        for i, r in enumerate(requests):
            history = r.target_history
            end = cast("datetime", r.history_end)
            timestamps = pd.date_range(end=end, periods=len(history), freq=freq)
            if timestamps[-1] != pd.Timestamp(end):
                raise ValueError(
                    f"`history_end` {r.history_end} does not fall on the "
                    f"{r.frequency.value} grid."
                )
            frames.append(
                pd.DataFrame(
                    {"item_id": str(i), "timestamp": timestamps, "target": history}
                )
            )
        df = pd.concat(frames, ignore_index=True)
        df["target"] = df["target"].astype("float32")

        # strict: a client that asked for text steering must not silently get
        # an unsteered forecast when its translation fails.
        texts = self._translator.translate_df(
            df,
            {str(i): cast("str", r.text) for i, r in enumerate(requests)},
            prediction_length=first.horizon,
            freq=freq,
            strict=True,
        )
        levels = sorted({q for r in requests for q in r.quantile_levels})
        pred = self._pipeline.predict_df(
            df,
            prediction_length=first.horizon,
            quantile_levels=levels,
            text=texts,
            freq=freq,
            cross_learning=False,
        )
        responses = []
        for i, req in enumerate(requests):
            rows = pred[pred["item_id"] == str(i)].sort_values("timestamp")
            responses.append(
                self._build_quantile_response(
                    req,
                    levels,
                    rows[[str(q) for q in levels]].to_numpy(),
                    rows["predictions"].to_numpy(),
                )
            )
        return responses

    def _build_bolt_response(
        self, req: TimeSeriesRequest, quantile_forecast: np.ndarray
    ) -> TimeSeriesResponse:
        # quantile_forecast: [9, horizon] at levels [0.1, ..., 0.9]
        median_idx = _BOLT_QUANTILE_LEVELS.index(0.5)
        mean = quantile_forecast[median_idx].tolist()

        quantiles = None
        if req.output_mode == OutputMode.QUANTILES:
            available = {
                str(q): quantile_forecast[i].tolist()
                for i, q in enumerate(_BOLT_QUANTILE_LEVELS)
            }
            # Return requested levels; fall back to nearest available
            quantiles = {
                str(q): available.get(str(q), quantile_forecast[median_idx].tolist())
                for q in req.quantile_levels
            }

        return TimeSeriesResponse(
            request_id=req.request_id,
            model_name=req.model_name,
            horizon=req.horizon,
            frequency=req.frequency.value,
            mean=mean,
            quantiles=quantiles,
        )

    def _build_quantile_response(
        self,
        req: TimeSeriesRequest,
        levels: list[float],
        quantile_forecast: np.ndarray,
        median: np.ndarray,
    ) -> TimeSeriesResponse:
        # quantile_forecast: [steps, len(levels)]; steps is 1 with aggregation
        quantiles = None
        if req.output_mode == OutputMode.QUANTILES:
            quantiles = {
                str(q): quantile_forecast[:, levels.index(q)].tolist()
                for q in req.quantile_levels
            }

        return TimeSeriesResponse(
            request_id=req.request_id,
            model_name=req.model_name,
            horizon=req.horizon,
            frequency=req.frequency.value,
            mean=median.tolist(),
            quantiles=quantiles,
        )

    def _build_sample_response(
        self, req: TimeSeriesRequest, samples: np.ndarray
    ) -> TimeSeriesResponse:
        # samples: [num_samples, horizon]
        mean = samples.mean(axis=0).tolist()

        quantiles = None
        if req.output_mode == OutputMode.QUANTILES:
            quantiles = {
                str(q): np.quantile(samples, q, axis=0).tolist()
                for q in req.quantile_levels
            }

        raw_samples = None
        if req.output_mode == OutputMode.SAMPLES:
            raw_samples = samples.tolist()

        return TimeSeriesResponse(
            request_id=req.request_id,
            model_name=req.model_name,
            horizon=req.horizon,
            frequency=req.frequency.value,
            mean=mean,
            quantiles=quantiles,
            samples=raw_samples,
        )
