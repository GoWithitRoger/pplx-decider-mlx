# pplx-decider-mlx

8-bit MLX runtime and streaming CPU converter for text-only inference with [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) on Apple Silicon.

Pre-converted Apache-2.0 weights (`4.18 GiB`, unquantized `readout.safetensors`) are on Hugging Face at [`Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit`](https://huggingface.co/Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit).

## What It Does (Example)

Give the model a piece of text (a meeting transcript, support ticket, or message thread) and a list of custom rubric or yes/no questions. Instead of generating text or JSON, it scores every question in one local forward pass (`~0.6s` on Apple Silicon) and returns calibrated probabilities directly from the readout head.

**Input:**

```text
Text:
  Speaker A: Let's lock the rubber case at 12 euros and skip the LCD screen.
  Speaker B: Agreed, let's go with that.

Questions:
  1. [score 0-3] How strongly does this excerpt reach a concrete group decision?
  2. [yes/no]    Did the speakers agree on a concrete constraint or choice?
```

**Actual output (`0.59s` on M-series Mac, `~5.5 GiB` unified memory):**

```json
{
  "decision_score": 2.96,
  "decision_probs": {"0": 0.002, "1": 0.004, "2": 0.024, "3": 0.969},
  "constraint_agreed_prob": 0.997
}
```

## 8-Bit MLX vs Upstream BF16

| Metric | Upstream BF16 (`perplexity-ai/pplx-decider-flash-v1.3`) | This 8-Bit MLX Text Build |
|---|---|---|
| **Weights on disk** | `9.08 GB` (2 shards, includes vision tower) | **`4.47 GB` (`4.18 GiB`)** (`2.03x` smaller) |
| **Hardware & memory** | CUDA GPU (`~8.5+ GiB` VRAM) | **Apple Silicon MLX (`~5.5 GiB` peak unified memory)** |
| **Quantization error** | Reference BF16 | **Max tensor RMSE `0.00022`** (max abs err `0.0044`, `0` NaN/Inf across all 249 quantized layers) |
| **Readout head & norms** | BF16 | **Unquantized BF16 (`0.0` quantization error)** |
| **Supported inputs** | Text, image, `locate` | **Text only** (`score`, `choice`, `noul` via `decide_isolated` or `decide_separate`) |

## Benchmarks

![Held-out AMI test meetings benchmark: 8-bit MLX vs keyword, earlier rubric, and position/length baselines](assets/pplx_mlx_benchmarks.png)

Full tables, confidence intervals, and open-development `AnnoMI` results are in the [Hugging Face model card](https://huggingface.co/Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit).

## Quickstart (`uv`)

Run the CLI directly with `uv`:

```bash
uv run --with git+https://github.com/GoWithitRoger/pplx-decider-mlx \
  pplx-decider-score \
  --text "Speaker A: Let's lock the rubber case at 12 euros and skip the LCD screen. Speaker B: Agreed."
```

Or add the package to a `uv` project:

```bash
uv add git+https://github.com/GoWithitRoger/pplx-decider-mlx
```

### Python API

```python
from pplx_decider_mlx import MLXPplxDecider

decider = MLXPplxDecider("Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit")
answers = decider.decide_isolated(
    state_text="Speaker A: Let's lock the rubber case at 12 euros and skip the LCD screen.\nSpeaker B: Agreed, let's go with that.",
    questions=[
        {
            "type": "score",
            "instructions": "Rate how strongly this excerpt reaches a concrete group decision.",
            "criteria": [
                "0 - None: ordinary chatter or description with no decision.",
                "1 - Mild option mention: passing suggestion without decision framing.",
                "2 - Active decision point: weighing options or converging on a choice.",
                "3 - Clear decision settled: explicit agreement or final choice.",
            ],
        },
        {
            "type": "noul",
            "instructions": "Did the speakers agree on a concrete constraint or choice?",
        },
    ],
)
print(answers[0]["score"], answers[1]["prob"])
decider.close()
```

## How It Works

`pplx-decider-flash-v1.3` uses a `Qwen3.5-4B` hybrid linear/full-attention backbone with non-causal full attention across the context and scoring questions. Standard causal runners do not match its readout protocol, and batching multiple questions naively lets sibling questions attend to each other.

- **`engine.py` (`MLXPplxDecider`):** Implements `separate` and `isolated` multi-question prefill in MLX. In `isolated` mode, `GatedDeltaNet` linear-attention layers run the shared context once, snapshot `(conv_state, delta_state)` via `ArraysCache`, and restart each question block from that state; full-attention layers restart RoPE at `offset = ctx_len` with a block-isolation mask (`(key == STATE) | (query == key) | (query == STATE)`).
- **`convert.py` (`pplx-decider-convert`):** Streams upstream BF16 weights on CPU via `os.pread` + `F_NOCACHE` (`< 2.0 GiB` peak RAM), drops the vision tower, quantizes linear and embedding layers to 8-bit affine MLX (`bits=8`, `group_size=64`), applies the `conv1d.weight` axis transpose and `Qwen3_5RMSNorm` `+1.0` offset, keeps `readout.safetensors` unquantized, and checks 924-key schema parity and finite values.
- **`cli.py` (`pplx-decider-score`):** CLI for scoring text or JSONL files locally.

## Reproducing the 8-Bit MLX Conversion

From a local BF16 snapshot of `perplexity-ai/pplx-decider-flash-v1.3`:

```bash
uv run pplx-decider-convert \
  --src-dir /path/to/pplx-decider-flash-v1.3 \
  --out-dir /path/to/pplx-decider-flash-v1.3-text-mlx-8bit
```

Or download from Hugging Face first:

```bash
uv run pplx-decider-convert \
  --download \
  --src-dir ./downloads/pplx-decider-flash-v1.3 \
  --out-dir ./pplx-decider-flash-v1.3-text-mlx-8bit
```

## Tests

Pure CPU, no model download required:

```bash
uv run --extra dev pytest
```

## Limitations

- Vision weights are removed to keep unified memory around `5.5 GiB`. Image inputs and `locate` span extraction are not supported in this build.

## Related

- [`Reconvene6465/inkling-2-mini-negotiation-persuasion-lora`](https://huggingface.co/Reconvene6465/inkling-2-mini-negotiation-persuasion-lora): PEFT LoRA adapter on `thinkingmachines/Inkling-2-Mini` for negotiation and persuasion conversations.

## License

Apache License 2.0. Preserves upstream `LICENSE` and `NOTICE` from [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (derived from `Qwen/Qwen3.5-4B`, Apache-2.0).
