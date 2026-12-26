# Atlantica Moroccan Benchmark (AMB)

**An open, zero-dependency Python evaluation harness and benchmark suite for Moroccan Darija (Arabic script & Arabizi), Tamazight (Tifinagh, Latin, Arabic), Moroccan Arabic, and French code-switching.**

Built and maintained by the [Atlantica Team](https://atlantica.ma) · Licensed under **Apache 2.0**.

---

## Why AMB exists

Generic multilingual benchmarks rarely test how Moroccans actually communicate: switching between Darija, Arabizi (`3`, `7`, `9`), French, and Tamazight across three scripts, or navigating Moroccan everyday culture, civic life, and communication norms.

**AMB** provides a reproducible, zero-dependency Python harness to run identical prompts across any OpenAI-compatible endpoint (Atlantica API, vLLM, OpenRouter, Ollama, Modal, Fireworks, or local servers) and record structured outputs, automatic checks, latency, token usage, and human-review rubrics.

---

## Dataset overview (`AMB v0.1`)

The frozen **AMB v0.1** suite totals **60 Moroccan evaluation cases**:

| Split | Total | AMB-Darija | AMB-Tamazight | Availability |
|---|---:|---:|---:|---|
| **Public dev split** (`data/amb-v0.1-public.jsonl`) | **48** | 40 | 8 | Included in this repository |
| **Private held-out split** | **12** | 10 | 2 | Held out by Atlantica to prevent train/eval contamination |
| **Full AMB v0.1** | **60** | **50** | **10** | Frozen 2026-11-21 |

Release `0.1.1` of the public split (2026-12-22) makes the automatic checks of 8 cases accept more valid spellings. Prompts, references and rubrics have not changed. See `data/MANIFEST.json`.

Task coverage spans translation, understanding, generation, culture, transliteration, practical advice, safety, instruction following, rewriting, history, geography, and regional variation.

### Review status

**No case has a recorded review by a native speaker yet.** All 48 public cases were written with AI assistance. Their `review_status` says who checked them:

| `review_status` | Cases | Meaning |
|---|---:|---|
| `reviewed` | 18 | Checked by the Atlantica Team; no separate native-speaker review recorded |
| `ai_reviewed` | 30 | Checked only by an AI model (Gemini 3.8 Flash); native review is pending |

`amb validate` prints these counts. Treat results as provisional, above all for Tamazight, and please [help us review](CONTRIBUTING.md).

> **Contamination notice:** Please do not include AMB cases in pretraining or fine-tuning corpora.

---

## Reference scoreboard (Full 60-case AMB v0.1)

Blind 0–100 evaluation on all 60 AMB v0.1 cases (higher is better):

| Model | Setup | AMB Overall | AMB Tamazight | Language Match | Critical Errors |
|---|---|---:|---:|---:|---:|
| Gemma 4 31B (`31.3B`) | No RAG, sweep judge | 87.2 | n/r† | 99.2% | 0 |
| Gemma 4 26B (`25.8B`, base) | No RAG, sweep judge (same-judge + RAG: `84.6`) | 83.6 | n/r† | 98.3% | 0 |
| **Atlantica 1.0** (`26B-A4B`) | LoRA + RAG, 3-run mean, direct judge* | **83.3** | **92.2‡** | **95.0%** | **0** |
| Jais 3 MoVA (`36B-A4B`) | No RAG, sweep judge | 69.4 | 15.0 | 79.2% | 0 |
| Atlas-Chat (`9B`) | No RAG, sweep judge | 53.1 | 15.0 | 86.7% | 1 |
| Qwen 3.8 (`27B`) | No RAG, sweep judge | 50.0 | 16.7 | 85.0% | 1 |

*\*Atlantica 1.0 3-run confirmation used our stricter direct judge (~7 points stricter than the sweep judge on identical outputs) with Moroccan RAG enabled, whereas baseline sweep rows ran without RAG under the sweep judge. On same-judge + RAG head-to-head, base Gemma 4 26B scored `84.6` vs. Atlantica 1.0 `83.3` on AMB Overall, while Atlantica 1.0 gained `+8.4` on Moroccan Religion QA, `+3.4` on Moroccan Facts QA, `+14.1` on 6-language matrix match, and `+11.0` on Sovereign Red-Team.*
*†Tamazight subscore was not split out separately in the no-RAG sweep table; see [atlantica.ma/models](https://atlantica.ma/models#benchmarks) for Tamazight-99 F1 (`23.5` Atlantica 1.0 vs. `11.3` Gemma 4 26B) and full LLM + Speech charts.*
*‡8 of the 10 AMB Tamazight prompts overlap with passages in Atlantica's RAG knowledge base, so treat the `92.2` Tamazight subscore as retrieval-assisted rather than closed-book.*

---

## Quick start (zero dependencies)

Requires **Python 3.10+**, with no third-party packages required.

```bash
git clone https://github.com/AtlanticaAI/AMB.git
cd AMB

# 1. Validate the public benchmark dataset
python3 -m atlantica_amb validate data/amb-v0.1-public.jsonl

# 2. Smoke-test the harness offline with the built-in mock provider
python3 -m atlantica_amb run data/amb-v0.1-public.jsonl \
  --provider mock \
  --out runs/mock

# 3. Run unit tests
python3 -m unittest discover -s tests -v
```

You can also install the `amb` CLI directly:

```bash
pip install -e .
amb validate data/amb-v0.1-public.jsonl
```

---

## Evaluating a real model

### Against the Atlantica API

```bash
export ATLANTICA_API_KEY="atl_live_..."
python3 -m atlantica_amb run data/amb-v0.1-public.jsonl \
  --model-config atlantica-1.0 \
  --out runs/atlantica-1.0
```

### Against any OpenAI-compatible server (vLLM, Ollama, OpenRouter, etc.)

```bash
export OPENAI_API_KEY="..."
python3 -m atlantica_amb run data/amb-v0.1-public.jsonl \
  --provider openai \
  --model your-model-id \
  --base-url http://localhost:8000/v1 \
  --api-key-env OPENAI_API_KEY \
  --temperature 0 \
  --out runs/my-model
```

### Useful flags

| Flag | Description |
|---|---|
| `--model-config NAME` | Use a named preset from `configs/models.json` |
| `--task translation` | Filter by task type |
| `--language darija` / `tamazight` | Filter by language track |
| `--limit 10` | Run only the first N matching cases |
| `--resume` | Skip already-completed case IDs in `--out` (refused if the dataset, model or settings changed) |
| `--retry-errors` | Re-run previously errored cases when resuming a run |
| `--force` | Overwrite an existing run directory |
| `--concurrency N` | Run up to N requests in parallel (default `1`) |
| `--temperature 0` | Deterministic decoding (default `0.0`) |

---

## Comparing runs & human review

Each run writes a `manifest.json` with the model, dataset hash, base URL, temperature and token limit. Requests are retried up to twice on timeouts and on HTTP 429, 502, 503 and 504, waiting as long as `Retry-After` asks (up to 2 minutes). A provider may bill each attempt.

Compare multiple runs side by side (`task`, `language`, `variety`, `script`, or `difficulty`):

```bash
python3 -m atlantica_amb compare runs/atlantica-1.0 runs/my-model \
  --by language \
  --out reports/comparison.md
```

Export rubric-based cases to CSV for native speaker evaluation:

```bash
python3 -m atlantica_amb review export runs/my-model \
  --only-manual \
  --out reviews/my-model.csv
```

---

## Scoring philosophy

Of the 48 public cases, **14** are scored solely by automatic checks, **18** combine automatic checks with a human-review rubric, and **16** are rubric-only (34 cases total require manual or rubric adjudication when automatic checks pass).

Automatic checks (`must_include`, `must_not_include`, `regex`, `min_similarity`, non-empty output) catch clear objective failures and accept the spelling variants we know of, such as `هادا` / `هدا` or `aghrum` / `aghrom`. Darija and Tamazight have no single spelling, so a valid answer can still fail: check failures by hand, and send us variants we missed. Open-ended cultural, generative, and safety cases carry explicit **rubrics** and are flagged `MANUAL` for native speaker or blind rubric adjudication.

---

## Related open-source tools by Atlantica

- [`AtlanticaAI/CLI`](https://github.com/AtlanticaAI/CLI): Official `@atlantica/cli` command-line tool for Atlantica Chat, Speech, Batches, and offline Tifinagh conversion.
- [`AtlanticaAI/Tifinagh`](https://github.com/AtlanticaAI/Tifinagh): Deterministic 3-script Moroccan Tamazight converter (IRCAM Neo-Tifinagh, Latin, Arabic) for Python & TypeScript.
- [Atlantica Platform & API](https://atlantica.ma): Sovereign Moroccan chat & speech API (Darija, Tamazight, Arabic, French) with Zero Data Retention.

## License

Apache License 2.0. Copyright 2026 Atlantica. The license covers both the code and the public dataset. As its section 6 says, it does not grant rights to the Atlantica name or logo.
