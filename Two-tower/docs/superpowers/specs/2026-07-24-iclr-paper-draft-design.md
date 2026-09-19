# ICLR Paper Draft Design

## Objective

Create an anonymous, English-language ICLR submission draft that can be uploaded
directly to Overleaf. The draft must use the official ICLR 2026 style as the
working baseline until a later conference template is released.

## Central Story

Smart-home streams are asynchronous, heterogeneous, and deployment-specific.
An event-query interface predicts the value of a requested device at a requested
future event time without first forcing all devices onto a common grid. Existing
ID-only device embeddings cannot explain which heterogeneous context events are
relevant and cannot represent unseen devices in a held-out home. The proposed
method therefore combines frozen textual device/home semantics with a
query-conditioned, layout-aware context readout.

## Claims

1. Event-query forecasting offers a common interface for irregular context
   events and arbitrary future device-time queries.
2. Frozen semantic device and home representations support relevance-aware
   selection from heterogeneous context.
3. The shared semantic representation enables held-out-home forecasting when
   target-home device IDs are unseen during training.

The evaluation protocol supports these claims but is not presented as a fourth
independent contribution.

## Evidence Policy

- Never invent experimental numbers.
- Existing verified results may appear only as clearly labeled preliminary
  evidence when their protocol differs from the final frozen protocol.
- Main semantic and leave-one-home-out result cells remain explicit pending
  markers until their corresponding runs are complete.
- Report pooled normalized RMSE as primary, with macro normalized RMSE,
  per-device, per-type, and horizon-stratified results as safeguards.
- State that future event times are supplied as queries; the method does not
  predict whether or when an event occurs.

## Manuscript Structure

- Abstract
- Introduction
- Related work
- Problem formulation
- Semantic event-query model
- Experimental protocol
- Results
- Analysis and limitations
- Conclusion
- Reproducibility, ethics, and LLM-use statements
- References
- Appendices for protocol details, device descriptions, per-device results, and
  additional ablations

## Overleaf File Structure

- `paper/iclr2026/main.tex`: document configuration, anonymous title, abstract,
  and section inclusion order.
- `paper/iclr2026/sections/*.tex`: one focused file per major section.
- `paper/iclr2026/figures/architecture.tex`: vector architecture figure that
  compiles without external image assets.
- `paper/iclr2026/references.bib`: verified primary-source references.
- `paper/iclr2026/README.md`: Overleaf upload and compilation instructions.
- `paper/iclr2026/AUTHOR_NOTES.md`: result registry, claim status, and all
  remaining author actions.
- Official ICLR style, bibliography style, and support files copied unchanged
  from the ICLR Master Template.

## Acceptance Criteria

- The project is anonymous by default and does not enable `\iclrfinalcopy`.
- The main file uses the official ICLR style and BibTeX style.
- Every section compiles through a single `main.tex`.
- Draft-result markers are centrally defined and visually obvious.
- Existing preliminary numbers match saved experiment summaries.
- No server labels, credentials, private paths, or author identities appear in
  the manuscript.
- A ZIP archive can be uploaded directly to Overleaf.

