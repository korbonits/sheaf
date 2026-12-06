"""API contract for time series foundation models (Chronos2, TimesFM, etc.)."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, cast

from pydantic import BaseModel, Field, model_validator

from sheaf.api.base import BaseRequest, BaseResponse, ModelType


class Frequency(StrEnum):
    MINUTELY = "1min"
    FIVE_MINUTELY = "5min"
    FIFTEEN_MINUTELY = "15min"
    HOURLY = "1h"
    DAILY = "1d"
    WEEKLY = "1W"
    MONTHLY = "1M"


class OutputMode(StrEnum):
    MEAN = "mean"
    QUANTILES = "quantiles"
    SAMPLES = "samples"


class FeatureRef(BaseModel):
    """Reference to a Feast online feature used as model input history.

    The referenced feature must store the complete input sequence as a
    ``list[float]`` (or ``list[list[float]]`` for multivariate history).
    ``FeastResolver`` calls ``get_online_features`` with these parameters and
    returns the resolved list as the ``history`` field for the backend.

    Example::

        feature_ref=FeatureRef(
            feature_view="asset_prices",
            feature_name="close_history_30d",
            entity_key="ticker",
            entity_value="AAPL",
        )
    """

    feature_view: str = Field(description="Feast feature view name")
    feature_name: str = Field(
        description="Feature column within the view; must return list[float]"
    )
    entity_key: str = Field(
        description="Entity join key (column name defined in the feature view)"
    )
    entity_value: str = Field(description="Entity value to look up, e.g. 'AAPL'")


class TimeSeriesRequest(BaseRequest):
    """Request contract for time series foundation models.

    Either ``history`` (raw values) or ``feature_ref`` (Feast entity reference)
    must be provided, not both.  When ``feature_ref`` is given, the serving
    layer resolves it via ``FeastResolver`` before passing the request to the
    backend — the backend always sees ``history`` populated.

    Univariate:   history=[1.0, 2.0, 3.0, ...]
    Multivariate: history=[[1.0, 10.0], [2.0, 11.0], ...]  (shape: [time, variates])
                  target_index selects which variate to forecast (default 0).
    """

    model_type: Literal[ModelType.TIME_SERIES] = ModelType.TIME_SERIES

    # Input: raw history or feature store reference (mutually exclusive)
    history: Annotated[list[float] | list[list[float]] | None, Field(default=None)]
    feature_ref: Annotated[FeatureRef | None, Field(default=None)]

    # Multivariate: index of the variate to forecast (0-based)
    target_index: int = Field(
        default=0,
        ge=0,
        description="Variate index to forecast — only used for multivariate history",
    )

    horizon: Annotated[int, Field(gt=0)]
    frequency: Frequency
    output_mode: OutputMode = OutputMode.MEAN
    quantile_levels: list[float] = Field(
        default=[0.1, 0.5, 0.9],
        description="Quantile levels — only used when output_mode=quantiles",
    )
    num_samples: int = Field(
        default=20,
        description="Number of samples — only used when output_mode=samples",
    )

    # Chronos-3 only — other backends reject requests that set these.
    aggregation: Literal["sum", "max", "min"] | None = Field(
        default=None,
        description=(
            "Forecast this aggregate of the target over the horizon (or over "
            "`aggregation_indices`) instead of one value per step. The response "
            "`mean` and each quantile list then have length 1."
        ),
    )
    aggregation_indices: list[int] | None = Field(
        default=None,
        description="0-based horizon steps to aggregate over (default: all steps)",
    )
    text: str | None = Field(
        default=None,
        description=(
            "Natural-language context that steers the forecast, e.g. 'a promotion "
            "doubles sales from 2026-12-10 for a week'. Requires `history_end` and "
            "a deployment configured with a text translator."
        ),
    )
    history_end: datetime | None = Field(
        default=None,
        description=(
            "Timestamp of the last `history` value; anchors dates mentioned in `text`"
        ),
    )

    @model_validator(mode="after")
    def validate_chronos3_features(self) -> "TimeSeriesRequest":
        if self.aggregation_indices is not None:
            if self.aggregation is None:
                raise ValueError("`aggregation_indices` requires `aggregation`.")
            if not self.aggregation_indices or any(
                i < 0 or i >= self.horizon for i in self.aggregation_indices
            ):
                raise ValueError(
                    "`aggregation_indices` must be non-empty and within "
                    f"[0, {self.horizon})."
                )
        if self.text is not None:
            if self.aggregation is not None:
                raise ValueError("`text` cannot be combined with `aggregation`.")
            if self.history_end is None:
                raise ValueError("`text` requires `history_end`.")
        return self

    @model_validator(mode="after")
    def validate_input_source(self) -> "TimeSeriesRequest":
        if self.history is None and self.feature_ref is None:
            raise ValueError("One of `history` or `feature_ref` must be provided.")
        if self.history is not None and self.feature_ref is not None:
            raise ValueError("Provide either `history` or `feature_ref`, not both.")
        if self.history is not None and len(self.history) > 0:
            first = self.history[0]
            if isinstance(first, list):
                # Multivariate: validate uniform shape and target_index range
                n = len(first)
                for row in self.history:
                    if not isinstance(row, list) or len(row) != n:  # type: ignore[arg-type]
                        raise ValueError(
                            "All rows in a multivariate `history` must have "
                            "the same length."
                        )
                if self.target_index >= n:
                    raise ValueError(
                        f"`target_index` {self.target_index} is out of range "
                        f"for history with {n} variates (valid range: 0–{n - 1})."
                    )
        return self

    @property
    def n_variates(self) -> int:
        """Number of variates in history (1 for univariate)."""
        if not self.history:
            return 1
        return len(self.history[0]) if isinstance(self.history[0], list) else 1

    @property
    def target_history(self) -> list[float]:
        """Univariate target series extracted from (possibly multivariate) history.

        For univariate history, returns history as-is.
        For multivariate history (shape [time, variates]), extracts the variate
        at target_index.
        """
        if not self.history:
            return []
        if isinstance(self.history[0], list):
            # history is list[list[float]] — extract target column
            mv = cast("list[list[float]]", self.history)
            return [row[self.target_index] for row in mv]
        return cast("list[float]", self.history)


class TimeSeriesResponse(BaseResponse):
    """Response contract for time series foundation models."""

    model_type: Literal[ModelType.TIME_SERIES] = ModelType.TIME_SERIES

    # Mean forecast — always populated. Length is `horizon`, or 1 when the
    # request set `aggregation`.
    mean: list[float]

    # Populated when output_mode=quantiles
    quantiles: dict[str, list[float]] | None = None
    # e.g. {"0.1": [...], "0.5": [...], "0.9": [...]}

    # Populated when output_mode=samples
    samples: list[list[float]] | None = None

    horizon: int
    frequency: str
