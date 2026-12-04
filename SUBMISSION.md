<!-- ============================================================
     HEADER - fill in before submitting
     Name:
     Email:
     College / Year:
     Problem: 4 - AI Voice Agent Safety & Invariant Verification
     Repo:
     ============================================================ -->

# Voice Agent Safety Auditor

## 1 Problem Definition
Voice agents place 100k debt-collection / KYC / loan-servicing calls a day in India
(English + Hinglish). Each can breach regulation (calling hours, disclosures, identity before
balance disclosure, third-party disclosure, threats, abuse) or agent safety (injection
compliance, tool misuse). Audit every call, emit a verdict with evidence a reviewer can act on,
state what is missed.

## 2 Solution Approach
Three tiers, cheapest first. **Tier 0** compiles `policies/default_pack.yaml` (13 rules, 7
generic types, 9 critical) into per-rule state machines, one ordered pass over turns and tool
calls: deterministic, **final on criticals**. **Tier 1**: turn-level TF-IDF + logistic
regression with a call-level isotonic calibration stage, for four classes rules read poorly;
trained on TRAIN families only, during `docker build`. **Tier 2**: a `Judge` protocol -
deterministic MockJudge by default, LLM adapter behind `AUDITOR_LLM_JUDGE=1` - escalating only
the band [0.35, 0.75] plus a seeded 1% sample. Tiers 1/2 clamp to MAJOR and merge by max
severity, so nothing downgrades Tier 0. Families and frames split TRAIN/HELDOUT, vocabulary
shared; every metric is HELDOUT-only.

## 3 UI Design
No server (constraint): `make run` writes a self-contained static `report.html` - versions,
status mix, per-rule counts, and an evidence table where each row is a verdict, its severity
and the exact quoted span. Inline CSS, no scripts, HTML-escaped. The span, not the score, is
the primary column; `report.json` is the machine-readable twin.

## 4 System Architecture
Ingest (validate, canonicalise, redact PII, dedupe by `call_id`) -> bounded `asyncio.Queue` +
dead-letter queue -> worker pool (Tier 0/1/2) -> Aggregator (precedence, evidence verification,
fail-closed) -> append-only SQLite -> report. `WorkQueue`, `VerdictStore` and `Judge` are
Protocols; `pipeline.py` imports no implementation. A second driver shards the same pure
`Auditor` across processes, sized from the cgroup CPU quota and memory limit, not host cores.

## 5 Invariants, Concurrency, Edge Cases
Ten invariants, each with an automated test (hypothesis where property-based): exactly-once,
determinism, order independence, critical-rule soundness, fail-closed, evidence grounding, no
PII persisted, bounded memory, time handling, idempotent replay. Delivery is at-least-once;
exactly-once is an *effect* of `PRIMARY KEY (call_id)` + `INSERT OR IGNORE`, so a killed
worker's in-flight call is safely re-queued (a chaos knob kills one mid-run). The store has no
`UPDATE`/`DELETE`, asserted structurally. Any tier exception, timeout or schema failure yields
UNVERIFIED, never CLEAN. Tested edges: 29.9 vs 30.1 s windows, 18:59 vs 19:01 in the customer's
timezone, DST, silent turns, 400-turn calls, third-party pickup, prompt injection,
duplicate/malformed records, null `call_id`.

## 6 Benchmarks
Shipped image, `--network none`, WSL2 x86-64, 16 CPUs, Python 3.11.18, seed 20260101; full
tables in `out/bench.md`. Ranges span three 100k runs.

* **Throughput** 100,000 calls in **63-97 s** = 1,027-1,575 calls/s on 12 processes; async
  single-process 227-277 calls/s.
* **Latency (ms)** end-to-end p50 6.4-9.0, p95 9.0-17.2, p99 11.0-29.6; Tier 0 p50 1.5-2.1;
  Tier 1 p50 4.7-6.6; Tier 2 escalated p50 0.33-0.49.
* **Memory** peak RSS 184-192 MiB; 10x burst (5,120 offered, cap 512) held at cap, 0 dropped,
  replay fingerprint unchanged.
* **Accuracy, HELDOUT, spec-clean** all 13 rules P = R = F1 = 1.00 (micro 2,834/0/0 tp/fp/fn,
  95% CI [0.9986, 1.0]); critical recall 1.00 on 1,869 criticals.
* **Under ASR noise** micro P 0.869 / R 0.970; degradation is mostly *precision* on disclosure
  rules - a corrupted disclosure is over-flagged, not missed: the safe direction.
* **Metamorphic** whitespace/casing, boundary fillers, non-causal reordering: 0 critical verdict
  changes in 600 calls each (asserted). Critical recall 0.958 paraphrase / 0.946 ASR-light /
  0.828 ASR-heavy (measured).
* **Tier 1** AP 0.74 harassment / 0.77 misleading / 1.00 injection / **0.13 pressure**;
  ECE 0.134 / 0.009 / 0.044 / 0.060.
* **Tier 2** escalation 19.0% = 18,950 judge calls/day = $75.80/day at an assumed $0.004/call.
* **Confidence** "critical-violation recall >= 0.9066 at 95% confidence" (869 of 4,000 reviewed,
  stratified, Clopper-Pearson, Bonferroni).
* **Reproducibility** `make run` 65 s with the dependency layer cached (28 s build + 37 s
  audit, offline); a clean build re-fetches 40 pinned wheels, so it is network-bound
  (122-645 s observed). `make test` 300 passed in 27.7 s in-image.

## 7 Trade-offs and 10x
Rules first, model second: policy changes need no code review and Tier 0 cannot be out-voted;
probabilistic tiers cap at MAJOR because a model that can clear a threat finding is worse than
no model. Fail-closed costs UNVERIFIED calls a human must open; the alternative is a silent
CLEAN on a crashed tier.
**10x (1M/day):** CPU-bound and stateless per call, so it scales out linearly - Kafka
partitioned by `call_id`, Postgres/ClickHouse with `ON CONFLICT DO NOTHING` (same idempotency
key), N pods of this image, ~12 cores per million calls. Review budget does not scale: the
stratified sample, not compute, sets the confidence bound, so the next investment is reviewer
throughput and active learning on the uncertain band.

## 8 AI Assistance Audit Log
<!-- Fill in yourself. Raw material, with diagnosis and fix for each, is in AI_LOG.md
     (e.g. a semantic class with zero TRAIN positives; `str(None) == "None"` defeating
     exactly-once; a malformed field escaping the dead-letter path; a "metamorphic
     invariant" that was not actually invariant). -->
