"""API contract for time series foundation models (Chronos2, TimesFM, etc.)."""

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


class ForecastStatement(BaseModel):
    """One thing known about the future of a series, in Chronos-3's vocabulary.

    Chronos-3 does not read free text: an LLM first rewrites it into
    statements like this one (``chronos.chronos3.text.Translator``).  Run that
    step client-side and send its output here; the fields mirror
    ``chronos.chronos3.text.Statement`` and steps count from the forecast
    start (0 is the first forecast step, -1 the last history step).
    """

    sentence: str = Field(description="The sentence the model reads")
    type: str = Field(
        description="Statement type, e.g. 'level_shift', 'spike', 'seasonality'"
    )
    episodes: list[tuple[int, int]] = Field(
        default_factory=list,
        description="(first, last) steps, inclusive, where the statement holds",
    )
    period_steps: int | None = Field(
        default=None, description="A seasonality's period, in steps"
    )
    lows: list[int] = Field(
        default_factory=list, description="Steps where a seasonality is at a low"
    )
    value_hints: list[float] = Field(
        default_factory=list,
        description="Raw values the sentence says the series reaches",
    )
    floor: float | None = Field(
        default=None, description="Clip the forecast from below where this holds"
    )
    ceiling: float | None = Field(
        default=None, description="Clip the forecast from above where this holds"
    )


class TimeSeriesRequest(BaseRequest):
    """Request contract for time series foundation models.

    Either ``history`` (raw values) or ``feature_ref`` (Feast entity reference)
    must be provided, not both.  When ``feature_ref`` is given, the serving
    layer resolves it via ``FeastResolver`` before passing the request to the
    backend — the backend always sees ``history`` populated.

    Univariate:   history=[1.0, 2.0, 3.0, ...]
    Multivariate: history=[[1.0, 10.0], [2.0, 11.0], ...]  (shape: [time, variates])
                  target_index selects which variate to forecast (default 0).
                  Chronos-2/3 and Moirai read every variate; the other
                  backends only read the target variate.

    Covariates (Chronos-2/3 and Moirai; other backends reject them):
        past_covariates={"price": [...], "promo": [...]}   one value per history step
        future_covariates={"promo": [...]}                  one value per forecast step
    A covariate that is known in advance appears in both: its past in
    ``past_covariates``, its future in ``future_covariates``.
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

    past_covariates: dict[str, list[float]] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Series observed alongside the target, by name. Each has one value "
            "per history step."
        ),
    )
    future_covariates: dict[str, list[float]] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Values known in advance for the forecast window, by name. Each has "
            "`horizon` values and must also be in `past_covariates`."
        ),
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
    statements: list[ForecastStatement] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Steer the forecast with statements about the future (a promotion, "
            "an outage, a planned change), already translated into Chronos-3's "
            "vocabulary"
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
        if self.statements is not None and self.aggregation is not None:
            raise ValueError("`statements` cannot be combined with `aggregation`.")
        return self

    def check_covariates(self) -> None:
        """Raise ValueError unless the covariates line up with history and horizon.

        Also called by backends, because with ``feature_ref`` the history is
        only known after Feast resolution.
        """
        past = self.past_covariates or {}
        future = self.future_covariates or {}
        for name, values in future.items():
            if name not in past:
                raise ValueError(
                    f"`future_covariates['{name}']` needs its past values in "
                    "`past_covariates`."
                )
            if len(values) != self.horizon:
                raise ValueError(
                    f"`future_covariates['{name}']` has {len(values)} values; "
                    f"expected `horizon` = {self.horizon}."
                )
        if self.history is None:
            return
        for name, values in past.items():
            if len(values) != len(self.history):
                raise ValueError(
                    f"`past_covariates['{name}']` has {len(values)} values; "
                    f"expected one per history step ({len(self.history)})."
                )

    @model_validator(mode="after")
    def validate_covariates(self) -> "TimeSeriesRequest":
        self.check_covariates()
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
    def has_covariates(self) -> bool:
        return bool(self.past_covariates or self.future_covariates)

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
