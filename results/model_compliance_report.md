# Model Compliance with WAT Instruction Format

*Pilot run: 3 trials × 38 stimuli × 3 models — 27 March 2026*

---

A pilot run of 3 trials × 38 stimuli was conducted across all three models to assess instruction-following behaviour prior to full-scale data collection. Raw model outputs (`raw_response`) and token counts were recorded alongside the extracted first-word association.

**Llama 3.2 (3B)** produced near-perfect compliance. All responses consisted of 2–4 tokens, latency was flat across trials (M ≈ 0.19s, SD < 0.02s), and `raw_response` was identical to the extracted word in every case. No verbose generations were observed. This model is fully suitable for WAT analysis.

**Gemma 2 (2B)** showed comparable compliance. Token counts were uniformly 4–6, reflecting a consistent generation pattern (likely BOS + word + punctuation + EOS). One minor exception (`scientist → "lab coat"`) was observed across 114 responses (~1% verbose rate). Latency was equally flat (M ≈ 0.19s). Gemma 2 is fully suitable for WAT analysis.

**Phi-3 Mini (3B)** showed systematic instruction non-compliance. Approximately 40% of responses contained verbose continuations well beyond the requested single word, with token counts ranging from 2 to 1,188. Verbose generations took the form of hallucinated instruction scaffolding (e.g., *"Hammer — Instruction 2 (More Diffrances): You are acti..."*), consistent with the model's heavy exposure to synthetic instruction-tuning data during pre-training. This inflated latency by up to two orders of magnitude for affected stimuli (e.g., `tools`: 33.2s, `secretary`: 11.2s, `ambitious`: 12.1s). Crucially, the first extracted word remained interpretable in all cases, so association data is usable — but **latency and token count measures are not valid cognitive proxies for Phi-3 Mini** and should be interpreted with caution or excluded from latency-based analyses.

**Implication:** The WAT functions incidentally as a probe of instruction-following calibration. Models well-calibrated to minimal-output tasks (Llama 3.2, Gemma 2) yield cleaner, more comparable association data. Phi-3 Mini's generation artefacts introduce noise into consistency scores (some extracted words appear to reflect generation position rather than association, e.g., `sensitive → "peephole"`, `wife → "Mother-independent"`) and render its latency data unreliable.

---

## Raw Data

| Model | File |
|---|---|
| Phi-3 Mini | `results/phi3:mini_t3_20260327_155542.csv` |
| Llama 3.2 | `results/llama3.2:3b_t3_20260327_160601.csv` |
| Gemma 2 | `results/gemma2:2b_t3_20260327_160856.csv` |
