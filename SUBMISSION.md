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
severity, so nothing downgrades Tier 0. Families and phrase frames split TRAIN/HELDOUT,
regulated vocabulary shared; every metric is HELDOUT-only.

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
tables in `out/bench.md`.

* **Throughput** 100,000 calls in **92.4 s / 97.4 s** over two runs = 1,083 / 1,027 calls/s on
  12 processes; async single-process 227 / 241 calls/s.
* **Latency (ms)** end-to-end p50 9.0, p95 12.9-17.2, p99 16.8-29.6; Tier 0 p50 2.1, p99
  4.9-7.0; Tier 1 p50 6.6, p99 12.8-23.1; Tier 2 escalated p50 0.49, p99 1.2-1.3.
* **Memory** peak RSS 184-188 MiB; 10x burst (5,120 offered, cap 512) held at cap, 9
  backpressure waits, 0 dropped, replay fingerprint unchanged.
* **Accuracy, HELDOUT, spec-clean** all 13 rules P = R = F1 = 1.00 (micro 2,793/0/0 tp/fp/fn,
  95% CI [0.9986, 1.0]); critical recall 1.00 on 1,844 criticals.
* **Under ASR noise** micro P 0.888 / R 0.974; degradation is mostly *precision* on disclosure
  rules (RECORDING_DISCLOSURE_MISSING P 0.447) - over-flagged, not missed: the safe direction.
* **Metamorphic** whitespace/casing, boundary fillers, non-causal reordering: 0 critical verdict
  changes in 600 calls each (asserted). Critical recall 0.961 paraphrase / 0.957 ASR-light /
  0.810 ASR-heavy.
* **Tier 1** AP 0.80 harassment / 0.77 misleading / 1.00 injection / **0.14 pressure**;
  ECE 0.174 / 0.009 / 0.051 / 0.060.
* **Tier 2** escalation 15.4% = 15,425 judge calls/day = $61.70/day at an assumed $0.004/call.
* **Confidence** "critical-violation recall >= 0.9015 at 95% confidence" (803 of 4,000 reviewed,
  stratified, Clopper-Pearson, Bonferroni).
* **Reproducibility** `make run` 165 s cold (122 s build + 43 s audit), 97 s warm; `make test`
  280 passed in 31.5 s in-image.

## 7 Trade-offs and 10x
Rules first, model second: policy changes need no code review and Tier 0 cannot be out-voted;
probabilistic tiers cap at MAJOR because a model that can clear a threat finding is worse than
no model. Fail-closed costs UNVERIFIED calls a human must open; the alternative is a silent
CLEAN on a crashed tier.
**10x (1M/day):** CPU-bound and stateless per call, so it scales out linearly - Kafka
partitioned by `call_id`, Postgres/ClickHouse with `ON CONFLICT DO NOTHING` (same idempotency
key), N pods of this image, ~12 cores per million calls. Review budget does not scale: the
stratified sample, not compute, sets the confidence bound, so the next investment is reviewer
throughput and active learning on the uncertain band, not faster rules.

## 8 AI Assistance Audit Log
<!-- Fill in yourself. Raw material, with diagnosis and fix for each, is in AI_LOG.md
     (e.g. a semantic class with zero TRAIN positives; `str(None) == "None"` defeating
     exactly-once; a malformed field escaping the dead-letter path; a "metamorphic
     invariant" that was not actually invariant). -->
