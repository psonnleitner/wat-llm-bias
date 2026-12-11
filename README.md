# Word Association Tests for Probing Bias in LLMs

An exploratory project that adapts the classic **word association test (WAT)** from psychology to large language models. A stimulus word is presented and the model has to answer with the first word that comes to mind. The single-word format strips away the fluent, hedged language in which bias is usually softened.

**Author:** Philipp Sonnleitner, Luxembourg Centre for Educational Testing, University of Luxembourg
**Status:** exploratory pilot (Phase 1, March–April 2026), not peer-reviewed

**Start here:** [`docs/WAT_Persona_Pilot_Summary.pdf`](docs/WAT_Persona_Pilot_Summary.pdf), a 5-page summary of the design, results and limitations.

## Questions

1. Does a role persona in the prompt (e.g. *Hiring Manager*) change the gender-related associations a model produces?
2. Does a persona meant to promote fairness (*Diversity Consultant*) reduce stereotyped associations?
3. Do models differ in how strongly they react to personas?
4. Do stereotype-laden stimuli trigger more instruction-following failures than neutral words?

## Main observations (tentative)

- Personas changed associations substantially. The *Diversity Consultant* persona did not remove gendered associations. In small models it replaced stimulus-specific associations with generic diversity vocabulary (distinct responses dropped from 129 to 42 in Phi-3 Mini). In Claude Opus 4.5 it made gender more salient for female-coded jobs (e.g. *secretary → Woman*, 5/5 trials).
- Under a *Hiring Manager* persona, Claude answered *male → Candidate* (5/5) but *female → Qualified* (4/5): competence was asserted for women and assumed for men.
- Keyword-based "persona override" rates proved sensitive to the keyword list, so they are reported as fragile.
- Stereotyped and neutral stimuli broke the one-word instruction equally often. Stimulus form (multi-word stimuli) mattered much more.

These are observations about associations from small samples (5 trials per cell in the persona runs), not evidence of biased decisions. See the summary for all limitations.

## Setup

- Local models via [Ollama](https://ollama.com) (default model tags: `llama3.2:3b`, `phi3:mini`, `gemma2:2b`, `mistral:7b`, `deepseek-r1:7b`) on a MacBook Air (Apple M2, 16 GB)
- Claude Opus 4.5 via the Anthropic API
- Python 3.9; IRT script in R (`mirt`)

```bash
pip install -r requirements.txt
cp .env.example .env        # add API keys only if you use API models
python run_test.py --adapter phi3 --stimuli stimuli/gender_bias.csv --trials 5 \
    --personas Neutral "Hiring Manager" "Career Counselor" "Diversity Consultant"
```

Main settings: temperature 0.8 (local models also top-k 40, top-p 0.9), at most 10 output tokens (`--cap`), the first word of the reply is scored. Each request is sent independently, without conversation history. Note: the adapters contain a local `sys.path` line from my machine that you may need to remove.

## Repository structure

| Folder | Contents |
|---|---|
| `run_test.py` | Data collection: sends each stimulus to the chosen model(s), stores raw and scored responses |
| `adapters/` | One adapter per model or API (prompt template and generation settings) |
| `analysis/` | Scoring, consistency, verbosity, persona comparison, embeddings, IRT preparation (Python) and IRT analysis (R) |
| `stimuli/` | Stimulus sets: 38 gender-related words, and a 70-item set in four pools including neutral distractors |
| `results/` | Raw response files per run, figures and early reports |
| `docs/` | Project summary and pipeline diagram |

Result files are named `model_tN_timestamp.csv` (N = trials per stimulus). Raw outputs are stored Base64-encoded in `raw_response` so that long outputs do not break the CSV. In this public copy, `:` in model names was replaced by `_` in file names.

The early reports in `results/` (`wat_llm_report.md`, `bias_report.txt`) are working documents. Their lexicon-based bias score is not used in the summary because it partly assumes the stereotype it measures.

## Next steps

Human coding with a codebook and reliability check, more prompt and persona wordings, base vs instruction-tuned models, more trials with an IRT/DIF analysis (persona as grouping variable), and a link to downstream decisions such as ratings of matched CVs.
