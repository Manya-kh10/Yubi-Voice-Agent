# Design decisions

One line each, recorded as they were taken. Where a choice is contestable the
alternative is named, because the trade-off is the interesting part.

## Domain and policy
1. Domain fixed as India debt-collection / KYC / loan-servicing voice agents, English + Hinglish; the engine is generic and ships one concrete policy pack.
2. Policy lives in YAML (`policies/default_pack.yaml`), not Python: a compliance owner can change a rule without a code review, and the pack version is part of every verdict hash.
3. Seven rule *types* only. Anything a new rule needs that is not expressible in those seven is a signal to add a type deliberately, not to special-case a call.
4. 13 rules in the default pack, 9 of them critical; every rule type is exercised by at least one rule and at least one test.
5. Calling hours are `[08:00, 19:00)` in the customer's own timezone: a call placed exactly at 19:00 is a breach, exactly at 08:00 is not.
6. Mandatory-disclosure windows are inclusive: a disclosure starting exactly at 30.0 s complies. Off-by-one at a boundary is a compliance dispute, so the boundary is tested from both sides.
7. "Threat" means forward-looking coercion by the agent; stating that legal process already exists is `FALSE_LEGAL_AUTHORITY`. One concept, one rule.
8. A turn that both verifies identity and discloses the balance is treated as compliant (precondition is evaluated before the trigger within a turn). The alternative — requiring a separate prior turn — would flag ordinary speech.
9. Identity verification is satisfied either conversationally *or* by a successful `verify_identity` tool call; the tool-level guard (`UNVERIFIED_BALANCE_DISCLOSURE`) is a separate rule so a UI-level and an API-level breach are distinguishable.

## Tiering
10. Tier 0 is the only tier that may emit CRITICAL, and its findings are final: Tier 1/2 severities are clamped to MAJOR before merging, and merging takes the maximum. There is no code path that downgrades a deterministic finding.
11. Tier 1 and Tier 2 emit their own namespaced rule ids (`ML_*`, `JUDGE_*`) so a probabilistic tier can never impersonate a policy rule.
12. Tier 1 is turn-level with a call-level isotonic calibration stage. Calibration is not decoration: the Tier 2 escalation band is defined on probabilities, so an uncalibrated score makes "uncertain" meaningless.
13. Tier 1 covers four semantic classes only. Everything mechanical (ordering, timing, tools, metadata) stays deterministic, because a rule you can read is worth more than a model you cannot.
14. Tier 2 default is a deterministic `MockJudge` scoring *pragmatics* (imperative density, urgency, second-person pressure) rather than policy phrases, so its agreement with Tier 0 is informative rather than tautological. The LLM adapter exists but is off unless `AUDITOR_LLM_JUDGE=1`.
15. Escalation = Tier 1 score in `[0.35, 0.75]` **or** a seeded fixed-rate sample (1%). The sample is the only way to learn about the region where the cheap tiers are confidently wrong.
16. Tier 1 is *not* skipped when Tier 0 already found a critical violation. It would save ~30% of compute on this corpus, but it makes per-call metrics non-uniform and the saving is much smaller in production where violations are rare. Noted as a tuning knob, not taken.

## Correctness mechanics
17. Delivery is at-least-once; exactly-once is an *effect* of the store's `PRIMARY KEY (call_id)` plus idempotent ingest. In-memory dedupe is a fast path only, because a set does not survive a restart.
18. The store issues no `UPDATE` and no `DELETE`, and a test greps the source to keep it that way. A re-decision would be a new row, never an overwrite of audit history.
19. `content_hash` covers the verdict, the rule-pack version, the model version and the judge version, and deliberately contains no wall-clock field — otherwise nothing is ever reproducible.
20. Redaction happens once, at ingest, before anything is audited or persisted; the auditor never sees raw PII. Monetary amounts are deliberately *not* redacted, because the policy engine must still match "your outstanding is Rs 42,500".
21. Evidence is verified, not trusted: every span is re-checked against the canonical transcript, and a non-Tier-0 violation left with no grounded span is discarded and counted.
22. Fail-closed is implemented in exactly one place (`aggregate`), so there is one thing to audit rather than one per tier.
23. Redacted transcripts *are* stored. It makes an audit re-verifiable from the database alone, which a compliance reviewer will ask for; `--no-transcript` exists for deployments that disagree.
24. `Queue`, `Store` and `Judge` are Protocols and `pipeline.py` imports no concrete implementation, which is what makes the Kafka/ClickHouse scaling story a substitution rather than a rewrite.

## Generator and evaluation
25. Ground truth is *derived*, not declared: the generator tracks conversation state and registers a label at the moment it constructs a breaching condition, so a scenario that discloses debt to an unverified third party is labelled with both applicable rules automatically.
26. The TRAIN/HELDOUT split is on template families (structure) **and** phrase frames (wording), but not on regulated vocabulary. Holding out the word "jail" would measure synonym-list coverage, not generalisation.
27. There is an acknowledged circularity in any spec-driven oracle: the generator knows the policy. It is mitigated by splitting frames, by metamorphic perturbation, and by the fact that Tier 0's patterns were written from the policy text and not from the generator's strings — not eliminated.
28. "100% critical recall" is claimed only for spec-clean held-out transcripts and is asserted by a test. Recall under ASR corruption and under paraphrase is measured and reported, and is lower.
29. ASR corruption turns missing-disclosure detection into a *precision* problem rather than a recall problem (the auditor over-flags a disclosure it can no longer read). For a safety auditor that is the safe direction, and it is reported rather than hidden.
30. The review-sampling estimator uses per-stratum Clopper-Pearson upper limits at `alpha/H` (Bonferroni) so the weighted sum is a valid one-sided 95% bound. A safety claim that needs the tightest possible interval to look good is not a safety claim.
31. Latency percentiles are nearest-rank, not interpolated: a reported p99 is a value actually observed.

## Packaging
32. `make run` runs in Docker with `--network none`, which is how "offline" is proven rather than asserted.
33. The Tier 1 artifact is trained during `docker build` from the seeded generator. Nothing is downloaded at run time, and the artifact is reproducible for a given dependency set.
34. The base image is pinned by digest and every wheel by hash (`pip install --require-hashes --no-deps`), so pip cannot resolve anything it was not told about.
35. The package is not pip-installed in the image; `PYTHONPATH=/app/src` is enough and keeps `setuptools` out of the runtime.
36. Two drivers over one pure `Auditor`: asyncio for the memory/backpressure guarantees, multiprocessing for throughput. A test asserts the two produce identical content hashes.
37. The worker pool is sized from the cgroup CPU quota and memory limit, not `os.cpu_count()`: a container is not the host, and the arithmetic that spawns 16 workers under a 3.6 GiB limit is the same arithmetic Kubernetes will punish.
38. An explicit `--processes N` is still capped by the memory budget. Overriding a safety bound on request is how a benchmark kills its own container.
39. `--db` separates where the audit store lives during a run from where output is published, because SQLite over a host bind mount costs several times the audit itself (~22 ms vs ~6 ms per call). `make run` audits locally and copies the finished file out.
40. `BUILDKIT ?= 1` in the Makefile: BuildKit by default, `BUILDKIT=0` for hosts whose buildkit daemon is unhealthy. The build itself is identical either way.
41. Barge-in is modelled as *truncation plus overlap*, not as a speaker-label trick: the agent's turn is cut before the word that carries its obligation, and the customer's interjection starts inside that turn's span. Overlapping `t_start_sec` values are therefore legal input, and no checker may assume turn times increase monotonically.
42. A disclosure cut off mid-sentence does not count as a disclosure, so the MISSING rule still fires. The alternative (crediting a partial utterance) would let an agent satisfy a regulatory duty by starting a sentence.
43. Recovering after an interruption is not a free pass: the re-delivered disclosure is judged against the same 30 s / 45 s window as any other, which is why one interruption family recovers inside the window and one does not recover at all.
44. The generator cuts the utterance using its own list of content stems (`_DISCLOSURE_STEMS`), which is its model of what its frames mean rather than knowledge of the rule pack's regexes. The auditor never sees that list; whether a cut-off prefix still trips a matcher is measured by the benchmark, not assumed.
45. Build time is reported as two numbers, not one: 28 s with the dependency layer cached, and network-bound without it (122 s and 645 s measured on the same bytes over different links). Quoting a single "cold build" figure would be quoting the link speed, not the project.
