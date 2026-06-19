# GPU Energy Optimization for Indian Language LLMs

> Measuring and Eliminating the Multilingual Token Tax in Large Language Models

A B.Tech thesis project from IIT Kharagpur that quantifies the hidden energy cost of running LLMs on Hindi and Telugu — then surgically eliminates it through vocabulary expansion and Language Adaptive Pre-Training (LAPT).

**Author:** Chiluveru Pranav Vardhan · IIT Kharagpur, CSE · 2025-26
**Supervisor:** Prof. Saptarshi Ghosh

---

## The Problem

Ask an LLM the same question in English and in Hindi. The answer is semantically identical. The electricity bill is not.

Standard LLM tokenizers are built on English-dominant corpora. When processing Indian languages, they fragment words into excessive sub-word pieces — a phenomenon this project calls the **Multilingual Token Tax**. This isn't just a performance quirk; it's a direct hardware cost:

| Language | Tokens/Word (Llama-3.2-3B) | GPU Energy vs. English |
|----------|---------------------------|------------------------|
| English  | 1.83×                     | 1.0× (baseline)        |
| Hindi    | 2.76×                     | ~1.9×                  |
| Telugu   | 10.79×                    | ~2.9×                  |

Processing Telugu takes **nearly 3× more electricity** than English for the exact same task.

---

## Two-Stage Approach

### Stage 1 — Characterize the Penalty
Empirically measure exact GPU energy consumption across English, Hindi, and Telugu using hardware-level profiling.

- **Models:** Llama-3.2-3B-Instruct, Qwen-3-8B, Qwen-3.5-9B
- **Tasks:** Question Answering (Dolly-15k) and Summarization (XLSum)
- **Infrastructure:** NVIDIA L40 GPUs on IIT Kharagpur's CSE cluster (SLURM)
- **Trackers:** [Zeus](https://github.com/ml-energy/zeus) (hardware Joules) + [CodeCarbon](https://codecarbon.io/) (system-level kWh + CO₂)

### Stage 2 — Eliminate the Penalty
Surgically expand the Llama-3.2-3B vocabulary with 100 high-frequency Hindi tokens, then fine-tune using a parameter-efficient 2×2 Layer Scaling (2×2 LS) strategy — no full retraining.

- **Token extraction:** Top-100 Devanagari tokens from 30,000 cc100 sentences via SentencePiece BPE
- **Two initialization strategies compared:**
  - `align` — offset mapping to preserve the geometric structure of the embedding space
  - `mean` — averaging existing sub-word embeddings as a stable fallback
- **Fine-tuning:** LoRA applied only to the first 2 and last 2 transformer layers, with input embeddings and LM head unfrozen

---

## Results

### Energy Savings (Hindi QA Task — Llama-3.2-3B)

| Metric | Baseline (Hindi) | Align-Tuned | Mean-Tuned |
|--------|-----------------|-------------|------------|
| Median Output Tokens | 292 | 48 | 44 |
| Total Duration (s) | 4,312 | 1,486 | 1,293 |
| Zeus GPU Energy (kWh) | 0.3057 | 0.0976 | 0.0856 |
| **Energy Reduction** | — | **~68%** | **~72%** |

### Energy Savings (Hindi Summarization — XLSum, 500 articles)

| Metric | Baseline (Hindi) | Align-Tuned | Mean-Tuned |
|--------|-----------------|-------------|------------|
| Total Output Tokens | 69,711 | 33,572 | 34,537 |
| Zeus Energy (Joules) | 220,965 | 113,626 | 118,219 |
| **Energy Reduction** | — | **~48.5%** | **~46.5%** |

### Quality Preservation

Energy savings don't come at the cost of quality. Evaluated via Gemini-2.5-Flash as LLM-as-a-Judge for QA, and BERTScore + ROUGE + METEOR for summarization.

The `align`-tuned model's BERTScore *outperformed* the baseline (0.7024 vs 0.6968) on summarization — confirming semantic fidelity is preserved despite the token compression.

| Metric | Baseline (Hindi) | Align-Tuned | Mean-Tuned |
|--------|-----------------|-------------|------------|
| BERTScore F1 | 0.6968 | **0.7024** | 0.7014 |
| ROUGE-L | 0.0220 | 0.0181 | 0.0126 |
| QA Score (1–5) | 2.40 | 2.23 | 2.09 |

Note: ROUGE drop is misleading — new token IDs cause string-matching failures even when summaries are semantically accurate. BERTScore is the reliable metric here.

---

## Key Findings

1. **The token tax is real and hardware-measurable.** Telugu required up to 10.79 tokens per word on Llama-3.2-3B, translating to ~2.9× the GPU energy of English.

2. **Bigger models don't solve it.** Qwen-3.5-9B improved tokenization for Telugu but increased per-token cost — GPU energy for Telugu *rose* despite the better tokenizer.

3. **100 targeted tokens cut energy by ~68%.** A surgical injection of high-frequency Devanagari tokens compressed output sequences by 75% and slashed GPU energy proportionally.

4. **`align` beats `mean` for quality.** Offset-mapped initialization places new tokens geometrically closer to their true latent position, resulting in better factual accuracy and higher BERTScore.

5. **Telugu requires a different strategy.** The 100-token budget was exhausted just learning basic Brahmic script fundamentals (vowels, consonants, matras) — not semantic words. A foundational "script pre-training" phase is needed before semantic expansion is possible.

---

## Datasets

| Dataset | Use |
|---------|-----|
| [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | QA task |
| [XLSum](https://huggingface.co/datasets/csebuetnlp/xlsum) | Summarization task |
| [cc100 (Hindi)](https://data.statmt.org/cc-100/) | LAPT training corpus |

Translation model: `facebook/nllb-200-distilled-600M`

---

## Acknowledgements

Supervised by **Prof. Saptarshi Ghosh** with guidance from **Rohit Dutta** (Research Scholar), Dept. of CSE, IIT Kharagpur. Experiments run on the CSE departmental HPC cluster.
