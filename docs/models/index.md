# Models

sheaf-serve ships ready-to-use backends for 20+ model types across
seven domains. Each backend lives behind an extras flag — install
only what you need.

## Catalogue

| Domain | Model | Backend (`backend=`) | Extras flag |
|---|---|---|---|
| **Time series** | Chronos-3 / Chronos-2 / Chronos-Bolt | `chronos2` | `time-series` |
| | TimesFM 2.5 / 3.0 | `timesfm` | `time-series` |
| | Moirai | `moirai` | `moirai` |
| **Tabular** | TabPFN v2 | `tabpfn` | `tabular` |
| **Audio (ASR)** | Whisper | `whisper` | `audio` |
| | faster-whisper | `faster-whisper` | `audio` |
| **Audio generation** | MusicGen | `musicgen` | `audio-generation` |
| **Text-to-speech** | Bark | `bark` | `tts` |
| | Kokoro | `kokoro` | `kokoro` |
| **Vision (embedding)** | OpenCLIP | `openclip` | `vision` |
| | DINOv2 | `dinov2` | `vision` |
| **Vision (segmentation)** | SAM2 | `sam2` | `vision` |
| **Vision (depth)** | Depth Anything v2 | `depth-anything` | `vision` |
| **Vision (detection)** | DETR / RT-DETR | `detr` | `vision` |
| **Vision (pose)** | ViTPose | `vitpose` | `pose` |
| **Vision (optical flow)** | RAFT | `raft` | `optical-flow` |
| **Vision (video)** | VideoMAE / TimeSformer | `videomae` | `video` |
| **Image diffusion** | FLUX (schnell / dev) | `flux` | `diffusion` |
| **Multimodal generation** | SDXL img2img / inpaint | `sdxl` | `multimodal-generation` |
| **Cross-modal embedding** | ImageBind | `imagebind` | `multimodal` (+ git install) |
| **Molecular (protein)** | ESM-3 | `esm3` | `molecular` (Python 3.12+) |
| **Genomics** | Nucleotide Transformer | `nucleotide-transformer` | `genomics` |
| **Small molecule** | MolFormer | `molformer` | `small-molecule` |
| **Materials** | MACE-MP-0 | `mace` | `materials` |
| **Weather** | GraphCast | `graphcast` | `weather` |
| **Earth observation** | Prithvi-EO | `prithvi` | `earth-observation` |
| **LiDAR / 3D** | PointNet | `pointnet` | `lidar` |

## Chronos-3

`backend="chronos2"` serves every Chronos family; pass
`backend_kwargs={"model_id": "amazon/chronos-3-tiny"}` (through `-large`;
base and large want a GPU). Two request fields are Chronos-3 only — other
models answer them with a 422:

```python
# One number for the whole horizon instead of one per step.
TimeSeriesRequest(
    model_name="c3", history=history, horizon=24, frequency=Frequency.HOURLY,
    aggregation="max",                # or "sum" / "min"
    aggregation_indices=[18, 19, 20], # optional: only these horizon steps
)   # response.mean and each quantile list have length 1

# Steer the forecast with natural language.
TimeSeriesRequest(
    model_name="c3", history=history, horizon=24, frequency=Frequency.HOURLY,
    text="Traffic returns from the failover region at noon tomorrow.",
    history_end=datetime(2026, 12, 1, 23),  # timestamp of history[-1]
)
```

Text steering needs a translator: Chronos-3 reads a restricted vocabulary,
and an LLM on Amazon Bedrock rewrites the request text into it — one LLM
call per text request, billed to your AWS account. Enable it per deployment:

```python
ModelSpec(
    name="c3", model_type=ModelType.TIME_SERIES, backend="chronos2",
    backend_kwargs={
        "model_id": "amazon/chronos-3-base",
        "translator_model_id": "us.anthropic.claude-haiku-5-5",
        "translator_region": "us-east-1",
    },
)
```

Install `sheaf-serve[time-series,chronos-text]` and give the replica AWS
credentials. The first text request also downloads the Qwen3-Embedding-0.6B
text encoder (1.2 GB). A translation that fails is an error, never a silent
unsteered forecast.

## TimesFM

`backend="timesfm"` needs `timesfm>=3.0` and serves
`google/timesfm-2.5-200m-pytorch` (default, Apache-2.0, fine on CPU) or
`google/timesfm-3.0-pytorch` — whose weights are under Google's TimesFM
Non-Commercial License. `horizon_len` (default 128) caps the horizon; longer
requests get a 422.

`time-series` (chronos-forecasting 3.x, numpy 2) and `moirai` (uni2ts,
numpy 1.26) cannot be installed together; serve them from separate
environments.

## Cross-cutting extras

| Extras flag | What it adds |
|---|---|
| `chronos-text` | Chronos-3 text steering (boto3 for the Bedrock translator) |
| `feast` | Feast online feature store integration ([Feast →](../concepts/feast.md)) |
| `modal` | Modal serverless deployment via `ModalServer` ([Modal →](../deployment/modal.md)) |
| `metrics` | Prometheus exporter (`/metrics` endpoint) |
| `tracing` | OpenTelemetry SDK + OTLP exporter |
| `batch` | Offline batch inference via Ray Data ([Batch →](../concepts/batch.md)) |
| `worker` | Async-job worker (Redis Streams) ([Worker →](../concepts/worker.md)) |
| `all` | Everything except narrow-Python or git-only extras |

## Usage shape

Every model type follows the same shape:

```python
from sheaf import ModelServer, ModelSpec
from sheaf.api.base import ModelType

server = ModelServer(models=[
    ModelSpec(
        name="<your-name>",
        model_type=ModelType.<TYPE>,
        backend="<backend-name-from-table>",
        backend_kwargs={...},
    ),
])
server.run()
```

The typed request and response live in `sheaf.api.<module>` —
`TimeSeriesRequest` in `sheaf.api.time_series`, `EmbeddingRequest` in
`sheaf.api.embedding`, etc. Inspect a backend's request schema with
the OpenAPI export ([OpenAPI →](../client/openapi.md)).

## Quickstart examples

The repo ships a runnable `examples/quickstart_<type>.py` for every
major category — go to
[`examples/`](https://github.com/korbonits/sheaf/tree/main/examples) on GitHub.

## Adding a new backend

If sheaf-serve doesn't ship the backend you need, the plugin model is
deliberately small: subclass `ModelBackend`, decorate with
`@register_backend("name")`, and reference it by name from
`ModelSpec.backend`. Or pass the class directly via
`ModelSpec.backend_cls` for one-off / private backends. See
[CONTRIBUTING.md](https://github.com/korbonits/sheaf/blob/main/CONTRIBUTING.md)
for the full walk-through.
