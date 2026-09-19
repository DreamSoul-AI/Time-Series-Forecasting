# Device Semantic Embedding Pilot Design

## Status

Approved in principle on 2026-07-30. This specification freezes the first
within-home mechanism pilot. It does not authorize a leave-one-home-out (LOHO)
claim or a full six-home experiment.

## Isolation and Preservation

The existing project is a read-only reference for this pilot:

- original project: `/root/Smart-Home-Assistant-pushu/Two-tower`;
- isolated implementation copy:
  `/root/Smart-Home-Assistant-pushu/Two-tower-semantic-pilot-20260730`;
- isolated output root:
  `/root/autodl-tmp/semantic_pilot_outputs/20260730`;
- pre-implementation source/config snapshot:
  `/root/autodl-tmp/semantic_pilot_backups/Two-tower_preimplementation_20260730T145422Z.tar.gz`;
- snapshot SHA-256:
  `0d1c961b0d745ada71c8d564252247be43cb24149eb6de259ab1a2a316ba5548`.

All implementation edits, new tests, semantic registries, caches, configurations,
and launch scripts are created only in the isolated copy. Existing data may be
read by absolute path but is not modified. Existing configurations,
checkpoints, prediction files, result summaries, and the legacy `output`
symlink are never reused as write targets.

Every pilot run performs a preflight check that resolves the checkpoint and
artifact paths and rejects any destination below the original project's legacy
output target. New configuration filenames and experiment identifiers use the
`semantic_pilot_20260730` namespace. Restoring the reference source/config state
requires only extracting the verified snapshot; existing data and experiment
outputs are outside that archive and remain independently untouched.

## Objective

Determine whether an ID-free textual description of a smart-home device carries
useful predictive information beyond:

1. a trainable device-ID lookup;
2. the device type alone; and
3. a parameter-matched but incorrectly assigned description.

The first decision is deliberately narrow: on HH105, can correct device
semantics reduce the performance loss caused by heterogeneous full context?
Only a positive result unlocks a separate LOHO design and run.

## Non-Goals

- Do not add a new relevance-gate architecture in this pilot.
- Do not use a vision-language model (VLM) to generate the primary device
  descriptions.
- Do not fine-tune the text encoder.
- Do not add a trainable per-device residual to the main semantic cells.
- Do not run uncapped context.
- Do not use home descriptions in the single-home pilot because they are
  constant within HH105 and therefore unidentifiable.
- Do not inspect or tune against the test split during the one-seed screening.

## Evidence and Starting Point

The frozen base configuration is the existing HH105 full-context setup:

- six-hour history;
- 30-minute query span;
- five-minute anchor interval;
- all selected HH105 context device types;
- per-device context cap of 32;
- `context_max_len=1192`;
- `query_max_len=421`;
- `timemixer_full` context backbone;
- `metadata_attention_hypernetwork` query decoder;
- seed 2 for the first screening.

Existing reference results show:

- query-only test nRMSE: 0.809065;
- full-context ID test nRMSE: 0.925698;
- Last test nRMSE on the aligned comparison: 0.748231.

These values motivate the experiment but are not reused as confirmation
results. The pilot compares models on one newly serialized and hashed query
registry.

## Semantic Metadata Contract

### Sources and Precedence

The registry is generated only from static metadata:

1. `protocol_v2_manifest.json` is authoritative for device function and
   query/context role.
2. `translatefiles.zip` provides official room and fine-grained function
   labels.
3. The floorplan sensor maps provide audited co-location relations. A light
   sensor may inherit the room of a co-located motion sensor when the relation
   is visible on the sensor map.
4. Missing or conflicting values are written as `unknown`; event traces are
   never used to infer semantic fields.

The six-home inventory contains 299 selected devices. The static sources provide
room labels for 287/299 devices after audited light/motion co-location
propagation. HH105 contains 46 selected devices, with room coverage for 45/46;
T101 remains `unknown`.

### Registry Schema

Each device row contains:

```yaml
device_key: "hh105:LS013"       # routing/join only
home_id: "hh105"                # routing/audit only
raw_device_id: "LS013"          # routing/audit only
sensor_type: "sensor"
function: "light"
role: "query"
modality: "continuous"
room:
  canonical: "bedroom"
  status: "derived"             # observed | derived | unknown
  source: "floorplan_colocation"
  confidence: 1.0
value_semantics:
  kind: "device_native_numeric"
  unit: null
  unit_status: "unknown"
relations:
  - kind: "co_located_with"
    target_device_key: "hh105:M013"
semantic_text: "..."
semantic_text_version: "device-semantic-v1"
evidence: []
quality_flags: []
leakage_safe: true
```

`device_key`, `home_id`, `raw_device_id`, event counts, value ranges, target
statistics, and split information are excluded from `semantic_text`.

### Canonical Text Template

Descriptions are rendered in English using one deterministic template:

> This device is a {function} sensor in the {room} of a residential home. It
> measures or indicates {physical function} in {unit or state space}. Audited
> relations: {relation summary}.

Rules:

- Unknown fields are rendered literally as `unknown`.
- Light values use `device-native numeric light intensity`; they are not called
  lux.
- Temperature values use `device-native numeric temperature value`; they are
  not assigned a physical unit without authoritative metadata.
- Binary motion, motion-area, and door devices use their declared state spaces.
- Relation targets are described by type and room, not by raw device ID.
- The generated text and all source fields are versioned and hashed.

## Text Encoding

The pilot fixes one encoder:

- model identifier: `sentence-transformers/all-MiniLM-L6-v2`;
- output dimension: 384;
- encoder parameters: frozen;
- inference mode: evaluation mode with deterministic inputs;
- text language: English;
- training-time encoder calls: none.

The build step caches one 384-dimensional vector per registry row. It records
the model identifier, resolved model revision, registry hash, text-template
version, tensor shape, dtype, and tensor checksum. If the declared model cannot
be loaded, the build fails rather than silently substituting another encoder.

The forecasting model trains only a small projection:

\[
e_d^{sem} = \operatorname{LN}(P(T(x_d))),
\]

where \(T(x_d)\) is the cached frozen text vector and \(P\) maps 384 dimensions
to the model dimension of 64.

## Device Embedding Interface

### Modes

One shared device provider exposes:

- `learned_id`: current trainable ID embedding, used only for reproduction;
- `type_only`: the same frozen text encoder and trainable 384-to-64 projection
  as `semantic_only`, but its deterministic text contains only the canonical
  function/type and modality; room, fine-grained function, and relations are
  rendered as `unknown`;
- `semantic_only`: frozen text table plus trainable projection;
- `semantic_plus_id`: reserved for a later diagnostic and not run in the
  screening.

In `semantic_only`, no trainable tensor may be indexed uniquely by device. The
integer sensor index is only a routing handle into the frozen semantic table.

### PAD and UNK

PAD and UNK are distinct entries:

- PAD is always masked and contributes a zero vector.
- UNK maps to a fixed `unknown device` text feature.
- A missing registry row is an error during pilot construction; it does not
  silently fall back to a learned ID.

### Required Integration Points

The same provider must feed:

1. context event tokens;
2. query tokens;
3. metadata attention/hypernetwork inputs; and
4. any other device-conditioned readout used by the selected configuration.

The current `timemixer_full` path contains a second private 128-row device-ID
embedding and clamps sensor IDs into that range. The semantic implementation
must bypass that lookup and receive the shared projected semantic tensor.
Replacing only the outer `SharedDeviceEmbedding` is invalid because context
events would still leak house-specific learned IDs.

For `semantic_only`:

- `head_mode=per_device` is forbidden;
- numeric sensor-ID room groups are forbidden;
- trainable ID residuals are forbidden;
- the private TimeMixer device lookup is forbidden.

## Data and Query Invariants

Every experimental cell uses identical:

- train/validation/test splits;
- anchors;
- context device set and truncation;
- query set and target values;
- normalization;
- batch size and optimizer budget;
- query ordering and masks.

The canonical query key contains:

```text
(home, target_device, anchor_time, query_time, horizon)
```

The ordered key list is serialized and hashed. Every prediction file must match
this hash and have 100% coverage before metrics are computed.

The first pilot remains within HH105 and keeps the existing training-only
per-device normalization. This normalization is not valid for LOHO and must not
be copied into a later cross-home protocol.

## Shuffled-Text Negative Control

The shuffled control preserves sensor type. For each HH105 device, the
room/function-detail/relation portion is reassigned from another device of the
same function/type using a fixed recorded permutation seed. The raw type token,
model size, frozen encoder, projection, optimizer, and data remain unchanged.

The permutation map is saved as an artifact. It must have no fixed points when
the type group contains more than one device. Singleton groups retain their type
description and replace richer fields with `unknown`; they are reported in the
control manifest.

## Experiment Funnel

### Stage A: Non-Training Checks

1. Build all 46 HH105 registry rows.
2. Verify that 45 rows have an audited/derived room and T101 is explicitly
   unknown.
3. Scan every semantic string for raw home/device identifiers.
4. Generate and checksum the text cache.
5. Inspect nearest neighbors as a diagnostic; this is not performance evidence.
6. Run a two-batch forward/backward test for each embedding mode.

### Stage B: One-Seed Validation Screening

The required cells are:

| Cell | Context | Device representation | Purpose |
|---|---|---|---|
| C1 | query-only | learned ID | Reproduce the low-interference reference |
| C2 | full | learned ID | Reproduce the context-interference reference |
| C3 | full | type-only | Test whether type alone explains any gain |
| C4 | full | type-matched shuffled text | Parameter-matched negative control |
| C5 | full | correct text | Core semantic test |

All cells use seed 2. Model selection uses validation only. The test evaluator
remains locked during this stage.

Define validation context-gap closure:

\[
R_{val} =
\frac{E^{val}_{C2} - E^{val}_{C5}}
     {E^{val}_{C2} - E^{val}_{C1}}.
\]

Stage B passes only if:

1. C5 validation pooled nRMSE is lower than C2;
2. C5 validation pooled nRMSE is lower than C4;
3. \(R_{val} \ge 25\%\);
4. C5 device-macro nRMSE is not more than 1% relatively worse than C2; and
5. neither light nor temperature nRMSE is more than 5% relatively worse than
   C2.

If Stage B fails, no new gate and no LOHO run are started. One audited revision
of the description template or integration bug is allowed, after which the
same predeclared cells are rerun.

### Stage C: Mechanism Attribution

If Stage B passes, run:

| Cell | Context | Device representation |
|---|---|---|
| C6 | query-only | correct text |

Compare `(C5 - C6)` with `(C2 - C1)`. This separates a better query identity
from improved use of heterogeneous context.

### Stage D: Three-Seed Confirmation

Run seeds 1, 2, and 3 for C1-C6, reusing already valid seed-2 artifacts. Unlock
the test evaluator once after all configurations and selection rules are
frozen.

Confirmation requires:

1. test context-gap closure \(R_{test} \ge 50\%\);
2. the 95% confidence interval lower bound for \(R_{test}\) is above 25%;
3. C5 improves over C4 by at least 0.01 absolute pooled nRMSE;
4. all three seeds agree on the direction of C5 versus C2 and C4;
5. device-macro nRMSE is not more than 1% relatively worse than C2; and
6. neither target type degrades by more than 5%.

Paired uncertainty is estimated by day-level moving-block bootstrap over
identical query keys. Per-query independent tests are forbidden because nearby
queries are temporally correlated.

Passing Stage D authorizes design of one strict LOHO fold. It does not itself
support a cross-home claim, and it does not remove Last as the required strong
baseline.

## Outputs

Each run records:

- complete resolved configuration;
- code/version fingerprint available in the workspace;
- registry and text-cache hashes;
- text encoder identifier and resolved revision;
- embedding mode and shuffle-map hash;
- seed;
- query-registry hash and coverage;
- training history and selected checkpoint;
- validation and locked-test predictions;
- pooled, device-macro, per-type, per-device, and horizon-bin metrics;
- runtime, maximum GPU memory, and failure status.

A single result registry is generated from artifacts rather than manually
copying values from logs.

## Error Handling

- Registry/vocabulary mismatch: fail before model construction.
- Missing semantic row: fail before training.
- Text cache hash mismatch: fail before training.
- Raw ID found in semantic text: fail registry validation.
- Semantic-only model contains a per-device trainable parameter: fail model
  validation.
- TimeMixer private ID lookup is reached in semantic-only mode: fail the
  integration test.
- Query hash or coverage differs across cells: invalidate the comparison.
- Checkpoint write failure: preserve logs, mark the arm failed, and do not
  compute a result from a partial checkpoint.

## Test Strategy

### Registry Tests

- source precedence and conflict handling;
- deterministic description rendering;
- 46/46 HH105 row coverage;
- 45/46 room coverage with T101 explicitly unknown;
- no raw ID/home ID leakage into semantic text;
- deterministic type-matched permutation.

### Embedding Tests

- cached vector shape and checksum;
- frozen encoder table receives no gradients;
- projection receives gradients;
- PAD is zero and distinct from UNK;
- semantic-only contains no trainable per-device rows;
- learned-ID reproduction retains the current parameter path.

### Model Tests

- semantic tensors reach context, query, and metadata paths;
- the TimeMixer private ID lookup is bypassed;
- output shape and masks match the learned-ID mode;
- changing only the semantic table changes both context and query
  representations;
- semantic-only works when two routing IDs share the same semantic vector;
- a two-batch overfit/smoke run produces finite loss and checkpoint artifacts.

### Experiment Tests

- all cells share the exact query hash;
- metric recomputation from predictions matches the run summary;
- no test metrics are loaded by the Stage B selector;
- block-bootstrap units are whole days, not individual rows.

## Estimated Schedule

- registry generation and audit: 2-4 hours;
- implementation and unit tests: 4-8 hours;
- smoke and integration debugging: 1-2 hours;
- five one-seed cells: approximately 45-90 minutes of GPU time;
- Stage B analysis: 1-2 hours.

The expected time to the first trustworthy go/no-go decision is one to two
working days. Three-seed confirmation adds approximately two to four GPU hours
after Stage B passes.

## Follow-On Boundary

A strict LOHO experiment is a separate design because it requires:

- train-home and held-out-home lists that cannot leak through the current joint
  loader;
- unseen-device-safe routing;
- source-only modality normalization;
- removal of target-home train/validation statistics;
- separate home-level reporting and uncertainty.

Home text, VLM-generated layout summaries, trainable ID residuals, and a new
relevance gate are considered only after the semantic-only HH105 mechanism
passes.
