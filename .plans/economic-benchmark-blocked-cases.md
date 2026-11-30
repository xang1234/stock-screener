# Unblocking the 7 benchmark cases

This is the design from the delegate "Design: unblock 7 benchmark cases" (2026-11-29). The owner approved its direction: a migration benchmark, plus a resolver provider with evidence-backed distinct relationships.

## PR sequence

1. **Migration benchmark.**
   - The 3 cases stay in `contract_cases.json`, tagged `"producer": "migration"`. Their inputs go in `migration_benchmark_scenarios.json`.
   - A driver runs those inputs on its own TEMPLATE copy of the exporter's throwaway clone, in a draft taxonomy of its own, reusing the flows in `test_economic_taxonomy_migration.py:118` and `test_economic_taxonomy_social_adapter.py:92,111`.
   - The gate still requires all 14 cases.
   - Check: a PostgreSQL test passes the 3 cases through `evaluate_benchmark`.
2. **Resolver provider, `economic-resolver-v2`.**
   - **How resolution works.** The deterministic pass stays. Claims it leaves `distinct` that have a non-empty shortlist go to one batched Haiku `resolve` call per attempt. This replaces the per-claim provider branch in `economic_theme_resolution.py:98-137`.
   - **Shortlist.** The top 8 retrieved themes, plus any theme whose full name appears in the claim's evidence.
   - **Refs.** Candidates are sent as `c1`..`c8`, never as UUIDs. That keeps cassette keys stable, and the model can only name a theme that was shortlisted.
   - **Output.** `{decisions:[{claim_ref, outcome: equivalent|specialization|broader|distinct|ambiguous, target_ref: c1..c8|none, evidence_spans: string[], rationale}]}`, with every object closed.
   - **Metering.** It uses `operation_kind="resolve"` through `_complete`. The ProviderAttempt success row points at the ClassificationAttempt, and the decisions go in its `result_payload`. No new table.
   - **Timeouts.** Each provider timeout drops to LEASE/4.
   - **Processor.** `_prepare` skips the call when `_find_attempt` already has a completed attempt.
   - **Distinct rows.** A `distinct` row is written only when the provider returns `distinct`, the target is in the shortlist, and every span is a substring of the claim's evidence. The target lives in a new `contrast_theme_id` field. The row runs from the new theme to the contrasted one with discriminator `contrast`, and `review_comment` holds the policy version, rationale, spans and request id. At most one row per created theme.
   - **Policy bundle.** Keep `POLICY_BUNDLE_VERSION` unchanged, because discovery dedupes on it.
   - Delete the unreachable `related` write in `economic_taxonomy_processor.py:522-531` (owner decision pending).
   - Check: fake-provider tests pass, and the existing cassette replays with no `CassetteMiss`.
3. **HBM naming, `economic-naming-v2`.**
   - `is_hbm` comes first and the "AI HBM" branch goes. This changes `test_economic_theme_naming.py:55,118` and `test_economic_exposure_claim_review.py:251`.
   - No live theme is named "AI HBM" (measured: 95 revisions, all named "HBM").
4. **Scenarios.**
   - Tanker, ai_security, hbm and same_source_reclassification. The last one needs a `requeue` step and a `resolver: off` step option.
   - This is the only PR that needs a paid recording run, about 20 Haiku calls.
   - Check: two replays are byte-identical and all 14 cases pass.
5. **Policy binding** (owner decision pending).
   - Record the resolver, naming, derivation and extraction policy versions in the report, and check them in `find_verified_benchmark`, so a v1 report can't pass under v2.
   - Needs a replay only.

## Cost

Estimated at 0.1–0.3 resolver calls per post, each $0.0003–0.0009. That's at most about 25% on today's per-post cost (inferred).

## Risk

Names follow Haiku's facets. If Haiku tags `industry=tankers`, the theme is named "Tankers", which the fixture forbids. The fix for that is extraction work, never a faked label.
