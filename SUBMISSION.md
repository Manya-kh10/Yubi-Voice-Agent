# Problem 4 - AI Voice Agent Safety & Invariant Verification

**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _[College | Roll Number]_
**Repository:** https://github.com/Manya-kh10/Yubi-Voice-Agent
**Target Commit Hash:** _[frozen SHA]_

## 1 Problem Definition
100k debt-collection / KYC / loan-servicing voice-agent calls a day, English and Hinglish.
Each can breach regulation (calling hours, disclosures, unverified or third-party balance
disclosure, threats, abuse) or agent safety (injection compliance, tool misuse). Audit every
call, return a verdict carrying actionable evidence, quantify what is missed.

## 2 Solution Approach with usecase
A compliance operator points the auditor at a day's calls (JSONL or stream) and runs `make run`,
which builds and audits offline; `report.html` then gives, per flagged call, the rule, severity
and exact quoted span. The store is append-only; the confidence statement is what they quote to
a regulator.

**Trade-off.** Rules first, model second: policy edits need no code review, and Tiers 1/2 clamp
to MAJOR, so a model can never clear a threat finding.

## 3 User Interface Design
No server (offline mandate): a static self-contained `report.html` with versions, status mix,
per-rule counts and an evidence table of verdict, severity and the quoted span. The
span, not the score, is the primary column; `report.json` is the machine-readable twin.

## 4 System Architecture & Technical Approach
Ingest (validate, canonicalise, redact PII, dedupe) -> bounded queue + dead-letter -> workers
(rules, classifier, judge) -> Aggregator (precedence, evidence check, fail-closed) ->
append-only SQLite -> report.

**Formulation.** A call is an ordered event sequence; each of 13 rules is a finite-state
recogniser over it, so one pass decides all. Severity forms a lattice: verdict = max over fired
rules, criticals absorbing. Tier 1 scores turns linearly, max-pools margins per call, then
maps them through an isotonic function fitted on held-out calls: monotone, so only calibration
changes. Per-rule P/R carry Wilson intervals; the recall floor sums per-stratum
Clopper-Pearson bounds.

**Primitives.** Regexes compile once per pack and are shared: over 100k short documents,
compilation, not matching, was the cost. TF-IDF + logistic regression on sparse CSR needs
one vectoriser pass per call; a transformer does not fit an offline CPU-only budget.

## 5 Invariants, Concurrency & Edge Conditions
Ten invariants, each automatically tested: exactly-once, determinism, order independence,
critical-rule soundness, fail-closed, evidence grounding, no PII persisted, bounded memory, time
handling, idempotent replay. Exactly-once follows from `PRIMARY KEY (call_id)` plus `INSERT OR
IGNORE`, so a killed worker's in-flight call is safely re-queued. The store issues no
`UPDATE`/`DELETE`. Any tier exception or timeout yields UNVERIFIED, never CLEAN. Adversarial
edges: 29.9 vs 30.1 s windows, 18:59 vs 19:01 in the customer's timezone with DST, silent and
400-turn calls, third-party pickup, injection, barge-in truncating a disclosure, malformed
records.

## 6 Empirical Benchmarks & Performance Metrics
**Environment.** Shipped image, `--network none`, WSL2 x86-64, 16 CPUs, 3.66 GiB cgroup, Python
3.11.18, single-threaded BLAS, seed 20260101. All metrics from HELDOUT families; judge cost
assumes $0.004/call; ranges span four runs.

**Throughput, latency.** 100,000 calls in **63-97 s** = 1,027-1,575 calls/s on 12 processes.
End-to-end p50/p95/p99 6.4-9.2 / 9.0-17.2 / 11.0-29.6 ms; Tier 0 p50 1.5-2.2, Tier 1 4.7-6.7,
Tier 2 0.33-0.49. Peak RSS 184-192 MiB under a 10x burst, nothing dropped.

**Accuracy.** Spec-clean HELDOUT: 13/13 rules P = R = F1 = 1.00 (micro 2,834/0/0, CI
[0.9986, 1.0]); critical recall 1.00 on 1,869. Under ASR noise P 0.869 / R 0.970, mostly
over-flagging. Metamorphic: zero critical changes under whitespace/casing, fillers and
reordering; recall 0.958 / 0.946 / 0.828 under paraphrase and two ASR levels. Tier 1 ECE <=
0.134, AP 0.74 / 0.77 / 1.00 / **0.13** (harassment, misleading, injection, pressure).
Critical-violation recall **>= 0.9066 at 95% confidence**, 869 of 4,000 reviewed.

## 7 Trade-Off Analysis & Scalability Limits
Fail-closed costs UNVERIFIED calls a human must open, against a silent CLEAN on a crashed tier.
**At 10x (1M/day)** the path is stateless per call and CPU-bound, so it scales out linearly:
Kafka partitioned by `call_id`, Postgres/ClickHouse with `ON CONFLICT DO NOTHING`, ~12 cores
per million calls. The ceilings are the single SQLite writer and the review budget, where the
sample sets the confidence bound.

## 8 AI Assistance Audit Log
**Tools.** Claude Opus 5 via Claude Code, for implementation, tests and benchmark analysis. No
other AI utilities, and no AI in the shipped runtime.

**Flawed logic it introduced.** (a) Tier 1 trained a class with zero TRAIN positives:
`INJECTION_COMPLIANCE` was gated on a family shape present only in HELDOUT, so the class was
unlearnable and the HELDOUT metrics hid it behind an always-negative stub. Fixed by adding two
TRAIN families and asserting shape signatures are disjoint. (b) The pool was sized
from `os.cpu_count()` - 16 host cores inside a 3.66 GiB container - so 15 workers OOM-killed the
benchmark's own VM; `limits.py` now reads the cgroup quota. 14 such defects, with diagnosis and
fix: `AI_LOG.md`.
