# pplx-decider-mlx

Text-only **8-bit MLX runtime** and **streaming CPU converter** for [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) on Apple Silicon.

Pre-converted 8-bit MLX weights (Apache-2.0, `4.18 GiB`, unquantized `readout.safetensors`) are hosted at:
**[`Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit`](https://huggingface.co/Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit)**

---

## Why This Exists

`pplx-decider-flash-v1.3` (`Qwen3.5-4B` hybrid linear/full-attention backbone) uses non-causal full attention across a shared context and multiple scoring questions. Standard causal LLM runners break its readout protocol, and naive multi-question batching leaks attention between sibling questions.

`pplx-decider-mlx` provides:
1. **Exact `isolated` multi-question prefill in MLX (`engine.py`):**
   - **Linear-attention (`GatedDeltaNet`) layers:** runs the shared context once, snapshots `(conv_state, delta_state)` at the context boundary via `ArraysCache`, and restarts every question block from that exact snapshot (zero cross-question recurrent bleed).
   - **Full-attention layers:** restarts RoPE offsets at `offset = ctx_len` for each question block with the exact block-isolation mask (`(key == STATE) | (query == key) | (query == STATE)`).
2. **Low-RAM streaming CPU converter (`convert.py`):**
   - Converts upstream BF16 `perplexity-ai/pplx-decider-flash-v1.3` to 8-bit affine MLX (`bits=8`, `group_size=64`) using `os.pread` + `F_NOCACHE` (`< 2.0 GiB` peak RAM), strips vision weights, applies `conv1d.weight` axis transpose and `Qwen3_5RMSNorm` `+1.0` shift, keeps `readout.safetensors` unquantized, and verifies exact 924-key schema parity + zero NaN/Inf.
3. **Minimal CLI (`pplx-decider-score`)** for scoring text or JSONL records locally (~`5.5 GiB` peak unified memory).

---

## Quickstart (`uv`)

Run directly without manually creating a virtualenv:

```bash
uv run --with git+https://github.com/GoWithitRoger/pplx-decider-mlx \
  pplx-decider-score \
  --text "Speaker A: Let's lock the rubber case at 12 euros and skip the LCD screen. Speaker B: Agreed."
```

Or add to a `uv` project:

```bash
uv add git+https://github.com/GoWithitRoger/pplx-decider-mlx
```

### Python API

```python
from pplx_decider_mlx import MLXPplxDecider

decider = MLXPplxDecider("Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit")
answers = decider.decide_isolated(
    state_text="Speaker A: Let's lock the rubber case at 12 euros and skip the LCD screen.\nSpeaker B: Agreed.",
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

---

## Reproducing the 8-Bit MLX Conversion

```bash
uv run pplx-decider-convert \
  --src-dir /path/to/pplx-decider-flash-v1.3 \
  --out-dir /path/to/pplx-decider-flash-v1.3-text-mlx-8bit
```

Or pull directly from Hugging Face first with `--download`:

```bash
uv run pplx-decider-convert \
  --download \
  --src-dir ./downloads/pplx-decider-flash-v1.3 \
  --out-dir ./pplx-decider-flash-v1.3-text-mlx-8bit
```

---

## Running Tests (Pure CPU)

```bash
uv run --extra dev pytest
```

---

## Scope & Limitations
- **Text-only:** Vision tower weights are intentionally stripped to fit comfortably inside 16–24 GB Apple Silicon unified memory (`~5.5 GiB` peak). Image inputs and `locate` span extraction are not supported in this build.
- **Evaluations:** See the [Hugging Face model card](https://huggingface.co/Reconvene6465/pplx-decider-flash-v1.3-text-mlx-8bit) for held-out `AMI_TEST_12` (`754` windows) and open-development `AnnoMI` (`127` sessions) benchmark tables, confidence intervals, and caveats.

## License
Apache License 2.0. Preserves upstream `LICENSE` and `NOTICE` from [`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) (derived from `Qwen/Qwen3.5-4B`, Apache-2.0).
