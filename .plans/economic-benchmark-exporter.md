# Economic taxonomy benchmark exporter

## Goal

Produce `benchmark-actual.json` for `scripts/run_economic_taxonomy_benchmark.py` by running each `benchmark_cases` fixture in `backend/tests/fixtures/economic_taxonomy/contract_cases.json` through the deployed processor, and derive every observed label mechanically from processor rows. Nobody writes observed labels by hand, and nothing is copied from a fixture's `required` or `forbidden` sections (runbook `docs/runbooks/economic-taxonomy-cutover.md:290-305`).

## Decisions

- **Isolation:** each case runs on its own `CREATE DATABASE ... TEMPLATE` copy of a clone of the live database. A fresh seed cannot reproduce the live anchor's semantic hash, which covers random `semantic_key`s and legacy mapping rows. The exporter restores a read-only `pg_dump` into a throwaway container, moves the clone's processing head back to the benchmark anchor, and stops if the anchor's rows no longer give its sealed hash. Fixture posts then resolve against the anchor, not the live themes. Discovery and processing are scoped to the case's lineages, so the clone's live backlog is never claimed. The case run does not republish shadow: the snapshot builder rejects live selections whose themes postdate the anchor, so the run reads the processing head and each case lineage's default attempt, which a shadow generation would select. The live database is only read. The runbook section is amended to match.
- **Provider:** record once, replay afterwards. Wrap the provider's `extract` and `review` calls. Key each response by a hash of operation, policy version, answer schema and the evidence payload, leaving out the `evidence_packet_id`, plus the model id, effort, output token cap and a hash of the system prompt. Each entry stores those provider settings, so a prompt or model change misses. A replay that misses a response fails the run. Recording is a separate, paid, approved step. Tests use a hand-built test cassette.
- **Inputs:** `backend/tests/fixtures/economic_taxonomy/benchmark_scenarios.json`. Each case lists ordered steps, and each step becomes one `EvidenceAdmission` (`economic_source_admission.py:74-97`). Each case also has `claim_anchors`, which map a claim alias to a phrase in the post text. The loader rejects any scenario file containing the string `theme:`, so inputs cannot carry outcomes. A case that needs a relationship uses sequential packets, because claims in one packet resolve against the input version and not against each other (`economic_taxonomy_processor.py:196-206`).

## Data shapes

`benchmark-actual.json`. The evaluator reads `taxonomy_hash`, `policy_bundle` and `cases`. Each case holds exactly the 5 category keys (`economic_taxonomy_benchmark.py:38-81`):

```json
{"taxonomy_hash": "<anchor semantic_hash>", "policy_bundle": "economic-taxonomy-v1",
 "fixture_version": 1, "scenarios_sha256": "...", "cassette_sha256": "...",
 "cases": {"<name>": {"identities": [], "relationships": [], "assignments": [],
   "interpretation_selections": [], "retractions": []}}}
```

`benchmark-evidence-map.json`. Per case, it records the anchor and processing-head taxonomy version ids, plus each step's alias, source, lineage, packet, request, completion code, attempt and review artifact ids. It also maps each label to the row ids it came from, and lists `unlabeled` rows.

## Label rules, each a pure function of rows

- **identities:** `theme:<slug(display_name)>` from `EconomicThemeRevision` in the processing head's taxonomy version. A theme the anchor already held counts only when the case's claims or relationships reach it, and only relationships the anchor did not hold count. A second theme with the same slug, the anchor's included, gets `theme:<slug>-duplicate`.
- **relationships:** from `EconomicThemeRelationship` (`snapshot_builder.py:213-217`). A specialization from S to T emits `S|T|specialization`, `S|T|narrower` and `T|S|broader`. Distinct and equivalent relationships emit both orders.
- **assignments:** `ClaimAssignment` joined to the generation's `InterpretationSelection` (`snapshot_builder.py:275-285`), emitted as `claim:<alias>->theme:<slug>`. A claim takes every anchor alias found in its `claim_payload.evidence_spans`. A claim that matches no anchor goes to `unlabeled`.
- **interpretation_selections:** emitted as `source:<s>->attempt:<step>` and `source:<s>->packet:<step>`, plus the `social:*` labels from Social refs and `reconciliation_state` (`snapshot_builder.py:518-527`). `source-family:<f>->one-current-interpretation` is emitted only when the family has exactly one selection.
- **retractions:** claims in `ClaimReviewArtifact.result_payload.held`, plus any attempt that `default_attempt()` served at an earlier step but not at the end, together with its claims.

## Known gaps: 7 of the 14 cases cannot pass on the current processor

The processor runs with no resolver provider (`economic_taxonomy_tasks.py:885-891`). The deterministic fallback never returns `related`, and a `distinct` outcome writes no relationship row (`economic_taxonomy_processor.py:485-486`). The blocked cases are tanker_segmentation, ai_security_mechanism_contrast, ai_memory_hbm_specificity, refining_split, social_consolidation, social_decision_conflict and same_source_reclassification. The exporter reports them as failures. It never fakes them. How to fix each one is an owner decision tracked separately.

## Build order, one verifiable unit each

1. `backend/app/services/economic_taxonomy_benchmark_export.py`: the label rules as pure functions over plain row tuples or dataclasses, with one unit test per rule and no database.
2. The record and replay provider in the same module. Add optional `provider` and `reservations` arguments to `build_default_economic_taxonomy_pipeline` (`economic_taxonomy_tasks.py:849`) so the deployed policy versions stay unchanged. Test that a missing response fails the run.
3. The copper_relationship_direction scenario and the per-case driver, run end to end on the PostgreSQL test database with a test cassette. The evaluator must pass copper.
4. The other 6 producible scenarios, then one paid recording run after owner approval. Replay twice and require byte-identical output.
5. `backend/scripts/export_economic_taxonomy_benchmark.py`, then the runbook amendment.
