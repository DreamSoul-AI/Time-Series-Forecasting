# Author notes and result registry

This file is internal writing guidance. It is not part of the compiled paper.

## Current status

The draft has a complete problem/method/protocol narrative. It is intentionally
not submission-ready because the semantic model, aligned six-home baselines,
and leave-one-home-out experiments are not complete. The abstract and conclusion
currently describe this distinction honestly.

## Verified preliminary values

These values have been rechecked against saved summaries and are reproduced in
Section 6 only as diagnostic evidence.

| Diagnostic | Setting | Verified value |
|---|---|---:|
| Last | aligned 305,240-query multi-type evaluation | pooled nRMSE 0.748231 |
| ID-only layout-aware | same query keys | pooled nRMSE 0.935676 |
| TimeMixer context | same query keys | pooled nRMSE 1.068969 |
| Full heterogeneous context | matched context ablation | test nRMSE 0.925698 |
| Capped discrete context | matched context ablation | test nRMSE 0.909743 |
| Query-device-only context | matched context ablation | test nRMSE 0.809065 |
| 1-hour history | light-sensor history pilot | pooled nRMSE 0.756964 |
| 2-hour history | light-sensor history pilot | pooled nRMSE 0.765384 |
| 4-hour history | light-sensor history pilot | pooled nRMSE 0.752944 |
| 6-hour history | light-sensor history pilot | pooled nRMSE 0.773592 |

Relative source files in the research workspace:

- `output/hh105_multitype_v2_m2m_uncapped_query_comparison/summary.json`
- `output/exp_hh105_multitype_v2_ctx_ablation_20260722/ablation_summary.json`
- The history pilot summary must be imported into the canonical result registry
  before final submission; do not treat its earlier experiment directory as a
  permanent paper artifact.

## Claim gates

### Claim 1: event-query interface

Required evidence:

- identical serialized evaluation query keys for every method;
- Last, EMA, at least two regular-grid baselines, and at least two
  irregular-time baselines;
- time/memory cost of grid construction and event-native inference;
- no C2-versus-C3 comparison using different query populations.

### Claim 2: semantic relevance

Required evidence:

- ID-only, type-only, semantic-only, semantic+ID, no-gate, and shuffled-text
  ablations;
- full-context performance that improves over the current 0.925698 diagnostic
  and closes the gap to query-only context;
- context removal and unrelated-device injection curves;
- relevance summaries by device type and room relation.

### Claim 3: held-out-home generalization

Required evidence:

- six leave-one-home-out folds;
- no target-home raw ID in vocabulary, normalization fitting, training, or
  validation;
- Last and unknown-ID baselines on identical target-home query keys;
- semantic-only result as the primary zero-shot model;
- optional low-shot adaptation kept separate from zero-shot results.

## Result replacement checklist

Replace every `\pending{}` marker only from a machine-readable result registry
containing:

- protocol manifest hash;
- code revision;
- configuration hash;
- seed;
- checkpoint status;
- query-key hash;
- number of homes, devices, and prediction points;
- pooled and macro normalized metrics;
- raw-unit metrics;
- per-device, per-type, and horizon tables;
- hardware, wall time, peak memory, and failures.

## Wording that remains prohibited

Do not write any of the following unless final aligned experiments support it:

- “state of the art”;
- “more context improves forecasting”;
- “MAHV or SemEQ outperforms persistence”;
- “zero-shot cross-home generalization is achieved”;
- “multi-to-multi is more accurate than multi-to-single”;
- “arbitrary-time forecasting” without stating that supervision and evaluation
  occur at supplied future event times.

## Pre-submission rewrite

After final results:

1. replace the preliminary-style abstract with quantitative headline results;
2. make Table 2 and Table 3 the center of the Results section;
3. move diagnostic single-seed tables to the appendix if space is tight;
4. shorten method exposition to keep the initial main text within nine pages;
5. add confidence intervals or mean and standard deviation over three seeds;
6. perform an anonymity scan and verify every BibTeX entry;
7. update the style files and policy statements if submitting after ICLR 2026.

