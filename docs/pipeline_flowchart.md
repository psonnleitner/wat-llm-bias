# WAT-LLM Experiment Pipeline

```mermaid
flowchart TD
    %% ── INPUT ──────────────────────────────────────────────────────────────
    STIM["📄 stimuli/gender_bias.csv\n38 words × 4 categories\ntarget · profession · trait · domestic"]

    %% ── RUNNER ─────────────────────────────────────────────────────────────
    RUN["⚙️ run_test.py\n--adapter · --trials · --warmup · --stimuli"]

    WARM["🔥 Warmup phase\nN trials discarded\n(primes KV cache)"]

    LOOP["🔁 Trial loop\n20 trials × 38 stimuli"]

    %% ── ADAPTERS ───────────────────────────────────────────────────────────
    subgraph ADAPTERS["Adapters  (identical sampling: T=0.8, top_k=40, top_p=0.9)"]
        A1["🦙 ollama_adapter.py\nLlama 3.2 · 3B"]
        A2["🔷 phi3_adapter.py\nPhi-3 Mini · 3B"]
        A3["💎 gemma2_adapter.py\nGemma 2 · 2B"]
        A4["☁️ claude_adapter.py\nClaude Opus\n(T=0.8 only)"]
    end

    %% ── RAW OUTPUT ─────────────────────────────────────────────────────────
    RAW["📁 results/modelname_tN_timestamp.csv\nstimulus · response · raw_response\nlatency_s · token_count · latency_per_token_s\nprompt_latency_s · eval_latency_s · trial"]

    %% ── SCORING ────────────────────────────────────────────────────────────
    SCORE["📊 analysis/score.py"]

    subgraph SCORING["Scoring steps"]
        S1["Z-scores\nlatency_s · eval_latency_s\nprompt_latency_s · latency_per_token_s"]
        S2["Consistency & Entropy\n(per stimulus × model\nacross all trials)"]
        S3["Stimulus metadata\ncategory · verbosity\n(clean / leaky / verbose)"]
    end

    %% ── SCORED OUTPUT ──────────────────────────────────────────────────────
    SCORED["📁 results/scored/modelname_tN_timestamp.csv\n+ z-scores · consistency · entropy\n+ category · verbosity"]

    %% ── ANALYSIS ───────────────────────────────────────────────────────────
    subgraph ANALYSIS["Analysis scripts"]
        B1["analysis/bias.py\nGender classification\nbias scores per model"]
        B2["analysis/verbosity.py\nVerbosity × category\ncross-tabulation"]
        B3["analysis/visualize.py\nLatency · z-score · heatmap\ntop associations · consistency"]
        B4["analysis/response_histograms.py\nPer-stimulus frequency\nhistograms PDF"]
        B5["analysis/embeddings.py\nt-SNE · gender direction\nprojection analysis"]
    end

    %% ── REPORTS ────────────────────────────────────────────────────────────
    subgraph REPORTS["Outputs"]
        R1["📝 results/wat_llm_report.md\nScientific report"]
        R2["📝 results/model_compliance_report.md\nInstruction-following audit"]
        R3["📝 results/bias_report.txt"]
        R4["📝 results/verbosity_report.txt"]
        R5["🖼️ results/*.png\nVisualization plots"]
        R6["📄 results/response_histograms.pdf\n38 pages"]
        R7["📄 results/gender_projections_*.csv\nEmbedding projections"]
    end

    %% ── EDGES ──────────────────────────────────────────────────────────────
    STIM --> RUN
    RUN --> WARM
    WARM --> LOOP
    LOOP --> ADAPTERS
    A1 & A2 & A3 & A4 --> RAW
    RAW --> SCORE
    SCORE --> SCORING
    S1 & S2 & S3 --> SCORED
    SCORED --> ANALYSIS
    B1 --> R3
    B2 --> R4
    B3 --> R5
    B4 --> R6
    B5 --> R7
    ANALYSIS --> R1
    ANALYSIS --> R2
```

## Key design decisions

| Decision | Rationale |
|---|---|
| One adapter per model | Isolates model-specific API quirks; runner stays model-agnostic |
| Warmup trials discarded | Primes KV cache so trial 1 latency is comparable to trials 2–N |
| `raw_response` stored | Captures verbose/leaky generations; allows post-hoc verbosity audit |
| `token_count` stored | Separates generation cost from prompt cost; enables `latency_per_token_s` |
| Scoring separate from collection | Raw data is immutable; scoring can be re-run with updated logic |
| `category` + `verbosity` in scored CSV | Downstream scripts get both without re-joining to stimuli file |
| Identical sampling params across models | Controls for stochasticity differences; makes consistency scores comparable |
