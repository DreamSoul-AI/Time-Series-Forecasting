# ICLR Paper Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an anonymous, upload-ready Overleaf draft for the semantic
event-query forecasting paper.

**Architecture:** Use the unmodified official ICLR 2026 style with a modular
LaTeX manuscript. Keep verified preliminary evidence separate from final main
tables, and define all missing result values through centralized draft macros.

**Tech Stack:** LaTeX2e, official ICLR 2026 style, BibTeX/natbib, TikZ,
booktabs, and Overleaf.

## Global Constraints

- The manuscript is English and anonymous by default.
- The initial-submission main-text target is at most nine pages.
- Future event times are supplied to the model as queries.
- No unverified result may be written as an empirical finding.
- Pooled normalized RMSE is primary; macro and stratified metrics are required.
- No server label, credential, private path, or author identity may enter the
  manuscript.

---

### Task 1: Official template and document shell

**Files:**
- Create: `paper/iclr2026/main.tex`
- Copy unchanged: `paper/iclr2026/iclr2026_conference.sty`
- Copy unchanged: `paper/iclr2026/iclr2026_conference.bst`
- Copy unchanged: `paper/iclr2026/fancyhdr.sty`
- Copy unchanged: `paper/iclr2026/natbib.sty`
- Copy unchanged: `paper/iclr2026/math_commands.tex`

**Interfaces:**
- Consumes: official `iclr2026.zip`.
- Produces: a single Overleaf entry point named `main.tex`.

- [ ] Copy the five official support files without modifying their contents.
- [ ] Create `main.tex` with anonymous authors and commented
      `\iclrfinalcopy`.
- [ ] Define `\pending{}` and verified-result macros in `main.tex`.
- [ ] Include every section in final reading order.

### Task 2: Scientific narrative and method

**Files:**
- Create: `paper/iclr2026/sections/01_introduction.tex`
- Create: `paper/iclr2026/sections/02_related_work.tex`
- Create: `paper/iclr2026/sections/03_problem.tex`
- Create: `paper/iclr2026/sections/04_method.tex`
- Create: `paper/iclr2026/figures/architecture.tex`

**Interfaces:**
- Consumes: the three approved claims and event-query task definition.
- Produces: a complete motivation-to-method chain with explicit equations.

- [ ] Write the introduction around asynchronous streams, semantic device
      identity, and held-out-home deployment.
- [ ] Position the work against grid forecasting, irregular-time models, and
      semantic representation learning.
- [ ] Formalize event context, future queries, normalization, and scope.
- [ ] Specify frozen semantic encoding, optional seen-device residuals,
      relevance gating, layout-aware readout, and training loss.
- [ ] Draw a self-contained TikZ architecture figure.

### Task 3: Protocol, results, and limitations

**Files:**
- Create: `paper/iclr2026/sections/05_experiments.tex`
- Create: `paper/iclr2026/sections/06_results.tex`
- Create: `paper/iclr2026/sections/07_analysis.tex`
- Create: `paper/iclr2026/sections/08_conclusion.tex`

**Interfaces:**
- Consumes: six-home protocol and saved preliminary summaries.
- Produces: final-table shells plus an auditable preliminary evidence section.

- [ ] Specify chronological splits, context/query device families, four-hour
      history, thirty-minute query horizon, and leave-one-home-out evaluation.
- [ ] Define persistence, grid, irregular-time, and model-ablation baselines.
- [ ] Add pending within-home, held-out-home, and semantic-ablation tables.
- [ ] Add verified history-length, heterogeneous-context, and strong-baseline
      preliminary tables with protocol caveats.
- [ ] State limitations concerning supplied future event times, metadata
      quality, privacy, compute, and protocol mismatch.

### Task 4: Reproducibility material and references

**Files:**
- Create: `paper/iclr2026/sections/09_statements.tex`
- Create: `paper/iclr2026/sections/appendix.tex`
- Create: `paper/iclr2026/references.bib`
- Create: `paper/iclr2026/README.md`
- Create: `paper/iclr2026/AUTHOR_NOTES.md`

**Interfaces:**
- Consumes: official ICLR policy and primary-source bibliographic metadata.
- Produces: submission statements, appendices, and author handoff.

- [ ] Add reproducibility, ethics, and significant-LLM-use statements.
- [ ] Add protocol, description-template, metric, and per-device appendices.
- [ ] Record only checked bibliographic entries from primary publication pages.
- [ ] Document Overleaf upload, anonymous submission, and camera-ready toggles.
- [ ] List every pending empirical value and its source experiment.

### Task 5: Validation and packaging

**Files:**
- Create: `paper/iclr2026/iclr-semantic-event-query-draft.zip`

**Interfaces:**
- Consumes: the complete paper directory.
- Produces: one Overleaf-uploadable archive.

- [ ] Check that every `\input{}` and bibliography target exists.
- [ ] Check balanced braces and scan logs for private paths, server labels,
      credentials, and accidental author identities.
- [ ] Verify that official style files match the downloaded template hashes.
- [ ] Package LaTeX, BibTeX, figure, and documentation sources at ZIP root.
- [ ] Report that local PDF compilation was unavailable if no TeX engine is
      installed, and provide the exact Overleaf compile path.

