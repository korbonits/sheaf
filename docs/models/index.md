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

# Steer the forecast with what you know about the future.
TimeSeriesRequest(
    model_name="c3", history=history, horizon=24, frequency=Frequency.HOURLY,
    statements=[
        ForecastStatement(
            sentence="a lasting positive level shift, occurring 12 steps into "
                     "the forecast window, with a height about 2.0 of the "
                     "context range.",
            type="level_shift",
            episodes=[(12, 23)],   # steps from the forecast start, inclusive
        ),
        ForecastStatement(sentence="an upper limit of 150.", type="censor",
                          ceiling=150.0),  # clips the forecast
    ],
)
```

Chronos-3 does not read free text. It reads statements in a restricted
vocabulary, and upstream's `Translator` uses an LLM to turn plain language
("traffic returns from the failover region at noon tomorrow") into them.
Sheaf takes the statements, not the text: run the translation wherever you
call Sheaf from, look at what it produced, and send it.

```python
from dataclasses import asdict
from chronos.chronos3.text import BedrockTranslator  # chronos-forecasting[text]

translator = BedrockTranslator("us.anthropic.claude-haiku-5-5")
texts = translator.translate_df(df, text, prediction_length=24)  # df: your history
statements = [asdict(st) for st in texts.items[item_id].statements]
# POST these as `statements` (JSON-serialisable as is)
```

This keeps the serving path deterministic and cacheable, with no LLM call,
cloud credentials or per-request spend inside the deployment. A statement
Chronos-3 would reject (unknown `type`, reversed episode, floor above
ceiling) or a horizon over 1024 steps gets a 422. The first steered request
downloads the Qwen3-Embedding-0.6B text encoder (1.2 GB).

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
