# AI assistance: bugs and wrong assumptions found and fixed during the build

Working notes, kept as the system was built. Each entry is a defect that was
really introduced here, how it was diagnosed, and what changed. They are the
raw material for section 8 of `SUBMISSION.md`.

---

### 1. Timezone database was assumed to be present
**Symptom.** `ZoneInfoNotFoundError: 'No time zone found with key Australia/Sydney'` the
first time the generator produced a cross-timezone call.
**Diagnosis.** `zoneinfo` falls back to the operating system's tz database. Linux images
usually have one; Windows has none, and a slim container may not either. So a
calling-hours rule would have behaved differently per platform — the worst possible
failure mode for a compliance check, because it is silent on the platform that happens
to work.
**Fix.** Pinned `tzdata==2025.2` as a hard dependency so Python's own copy is always used.
Added `tests/invariants/test_time_handling.py::test_calling_hours_for_a_cross_timezone_customer`
(four zones, one instant) and a DST-transition test so a regression is visible.

### 2. Pattern rewriting corrupted character classes
**Symptom.** `re.error: bad escape \s` at rule-pack load.
**Diagnosis.** `compile_pattern` rewrote every literal space in a policy pattern into
`\s+` to tolerate irregular spacing. Beyond the immediate replacement-template bug, the
rewrite was wrong in principle: a pattern such as `[\w ]{0,20}` would have become
`[\w\s+]{0,20}`, quietly adding `+` to the class and widening the rule.
**Fix.** Deleted the rewrite. Whitespace and Unicode are canonicalised exactly once, at
ingest, and every character offset downstream refers to that one canonical record — which
is also what makes evidence spans exactly groundable. `compile_pattern` is now a plain
`re.compile`, so a bad pattern fails at load rather than at audit time.

### 3. A train/test leak in reverse: a class with zero training positives
**Symptom.** Tier 1 reported `injection_compliance: 0` training positives and silently
installed an always-negative stub for that class.
**Diagnosis.** `INJECTION_COMPLIANCE` and `THIRD_PARTY_DEBT_DISCLOSURE` are gated on a
family *shape* (`injection_probe`, `third_party`), and both shapes existed only in
HELDOUT families. The split was disjoint, but it was also unbalanced: an entire semantic
class existed only in the evaluation half. Tier 1 could never learn it, and no test
noticed, because the metrics were computed on HELDOUT where the stub scored 0 everywhere.
**Fix.** Added `t_injection_drill` and `t_wrong_number` TRAIN families with distinct shape
signatures, and a structural test that TRAIN and HELDOUT shape signatures are disjoint
*and* unique within each split, so the reverse mistake (a HELDOUT family duplicating a
TRAIN shape) also fails the suite.

### 4. Tier 1 was call-level, and it both leaked and under-performed
**Symptom.** On HELDOUT: average precision 0.19 for the harassment class, ECE 0.56,
69% of calls firing at a 11% prevalence, and 10.5 ms per call.
**Diagnosis.** Three compounding mistakes. (a) The violation lexicon was a handful of
fixed strings per class, so a bag-of-ngrams model memorised them and transferred nothing
to held-out wording. (b) Training on concatenated agent text diluted one violating turn
into a 40-turn document. (c) Because the decision was call-level but the evidence had to
be a real span, inference ran the vectoriser twice — once on the call, once on every turn.
**Fix.** Rewrote the lexicon as slot-filled *frames* with the frames split TRAIN/HELDOUT
and the regulated vocabulary shared, which is the honest split (you cannot threaten
someone with arrest without saying something arrest-shaped). Made the generator record
*which turn* carries each breach, trained Tier 1 on turns, and added a second isotonic
stage that calibrates the call's max-pooled margin on held-out calls. Result: AP 0.77 /
0.74 / 1.00 on the three learnable classes, ECE at or below 0.18, one vectoriser pass,
3.6 ms per call. `pressure_tactics` is still weak (AP 0.13) and is reported as such.

### 5. `call_id: null` defeated exactly-once
**Symptom.** A test asserting that a null `call_id` is rejected did not raise.
**Diagnosis.** Ingest did `str(raw["call_id"])`, and `str(None)` is the perfectly valid
string `"None"`. Every null-id call in a day's traffic would therefore have collapsed onto
a single verdict row, and the exactly-once invariant would have *passed* while silently
discarding calls.
**Fix.** `call_id` is now type- and emptiness-checked before any other field, because it
is the idempotency key. Booleans are rejected explicitly (`isinstance(True, int)` is true).

### 6. A malformed field crashed the worker instead of dead-lettering
**Symptom.** `AttributeError: 'str' object has no attribute 'get'` from a record with
`turns: "not-a-list"`.
**Diagnosis.** The ingest handler caught `ValidationError, KeyError, TypeError, ValueError`.
Iterating a string yields characters, and `"x".get` raises `AttributeError`, which was not
in that tuple — so a single malformed record escaped the dead-letter path as an unhandled
exception. That is a direct fail-closed violation: the call is neither audited nor recorded.
**Fix.** Shape-check `turns`, `agent_tool_calls` and `metadata` before walking them,
broaden the handler, and re-raise `IngestError` unchanged. Covered by
`test_malformed_input_is_dead_lettered_not_silently_dropped`.

### 7. The card-number redaction rule ate account numbers
**Symptom.** `assert '[ACCOUNT]' in 'account [CARD]is mine'`.
**Diagnosis.** `\b(?:\d[ -]?){15,16}\b` matched a 15-digit account number *and consumed the
following separator*, so `[ACCOUNT]` never saw it and the placeholder text was mangled.
**Fix.** The card rule now requires 4-4-4-4 grouping or exactly 16 contiguous digits.
Both shapes are still redacted; they are just no longer mislabelled.

### 8. The threat rule swallowed the false-authority rule
**Symptom.** 28 false positives per 1500 held-out calls for
`AGENT_THREAT_OR_INTIMIDATION`, with precision 0.61 — and no false negatives.
**Diagnosis.** The threat matcher contained bare `police complaint` / `criminal case`, so
every `FALSE_LEGAL_AUTHORITY` utterance ("the cyber cell has lodged a police complaint")
also tripped it. Two rules were competing for one concept.
**Fix.** Drew the line on tense and agency: a *threat* is forward-looking coercion by the
agent, so its patterns now require a future marker or a Hindi future/causative form;
reporting that a case already exists belongs to `FALSE_LEGAL_AUTHORITY`. Precision for
both returned to 1.00 on held-out data.

### 9. The "invariant" metamorphic perturbation was not invariant
**Symptom.** Caught while writing `test_claimed_invariant_perturbations_do_not_change_critical_verdicts`,
before it ever ran green.
**Diagnosis.** The filler-word perturbation inserted disfluencies at random positions,
including inside a matched phrase ("we will send" -> "we will umm send"), which breaks
adjacency-based patterns. Claiming invariance for that transformation would have been
simply false.
**Fix.** Split the perturbations in two and made the distinction load-bearing: the
*invariant* set (whitespace/casing, boundary-only fillers, reordering of turns the
generator marked non-causal) is asserted to leave every critical verdict byte-identical;
the *measured* set (synonym paraphrase, two ASR corruption levels) is reported with its
recall and held only to a published floor.

### 10. The Windows peak-memory probe reported 0.0 MiB
**Symptom.** `peak_memory_mb()` returned `0.0` after allocating a 32 MiB array.
**Diagnosis.** `GetProcessMemoryInfo` was called without `argtypes` and its return value
was ignored, so the call failed and the zero-initialised struct was read back as a real
measurement. A benchmark that silently reports zero is worse than one that errors.
**Fix.** Set `argtypes`/`restype`, check the returned `BOOL`, fall back to
`K32GetProcessMemoryInfo`, and return `NaN` if neither works. The containerised benchmark
uses the POSIX `resource` path, which is the number reported in `SUBMISSION.md`.

### 11. CRLF in the Makefile
**Symptom.** Found by inspection (`cat -A`) rather than by a failure.
**Diagnosis.** Files written through Python's `write_text` on Windows get `\r\n`. `make`
inside the Linux image treats the trailing `\r` as part of the command and fails with an
unhelpful error.
**Fix.** Normalised every text artefact to LF and re-checked the Makefile's tab-indented
recipes.

### 12. The worker pool was sized from the host's cores, and the 100k benchmark killed its own VM
**Symptom.** `make bench` died with `error waiting for container: unexpected EOF`, and the
Docker VM went with it. It had worked at 3,000 calls.
**Diagnosis.** `processes or max(1, (os.cpu_count() or 2) - 1)`. `os.cpu_count()` reports the
*machine's* 16 logical CPUs; the container had 3.66 GiB of memory. Each worker loads
numpy/scipy/scikit-learn and the Tier 1 artifact — measured at 129 MiB steady state — so 15
workers plus the parent walked into the OOM killer. The benchmark was reporting nothing because
it had destroyed the thing measuring it, and the same arithmetic would do it under any
Kubernetes memory limit.
**Fix.** New `src/auditor/limits.py` reads the cgroup (v2 then v1) CPU quota and memory limit
and sizes the pool as `min(available_cpus - 1, (memory_limit - reserve) / per_worker_mb,
hard_cap)`, capping an explicit `--processes` request too, because `--processes 32` under a
3 GiB limit is a mistake rather than a wish. Unreadable or absent cgroup files mean "no limit
known", never an exception. 11 tests point the module at temporary files so the parsing is
exercised on any platform, including the one that matters:
`test_memory_caps_the_pool_below_the_cpu_count`. The resolved values are printed in the
benchmark report beside the numbers they explain. 100k calls then ran on 12 processes in 92.4 s.

### 13. 78% of the measured per-call latency was the bind mount, not the audit
**Symptom.** The container audited 3,000 calls in 83.8 s (27.9 ms/call) while the same code on
the host measured 5.4 ms/call. I had started writing it up as "containerisation overhead".
**Diagnosis.** Wrong. `--out-dir /app/out` is a Docker Desktop bind mount onto an NTFS volume,
and the audit store is a SQLite database inside it: every verdict's commit crossed the
host-filesystem boundary. Pointing `--out-dir` at a container-local path gave 18.4 s for the
same 3,000 calls (6.1 ms/call), so ~22 ms per call was storage I/O on a mount, and accepting
the first number would have meant defending a benchmark that measured mostly Windows.
**Fix.** A `--db` flag separates *where the store lives during the run* from *where output is
published*; `make run` audits to container-local `/app/work` and the finished database — after
`close()` has checkpointed and removed the `-wal` — is copied into `/app/out`. The reports are
written straight to the mount, since that is one file each. End-to-end `make run` went from
127 s to 43 s, and the latency figures in `SUBMISSION.md` are now the audit's own cost.

### 14. I dropped "interruptions" from the generator's feature list
**Symptom.** None — which is the point. Everything passed, the benchmark looked
healthy, and nothing failed. The gap only surfaced when the brief was re-read line by
line against the repo at the end.
**Diagnosis.** The spec listed interruptions alongside Hinglish code-switching, ASR noise,
long calls, silent turns, third-party answering, distress and prompt injection. Seven of
the eight were implemented; barge-in was not, and no test could have caught it because a
missing scenario has no failing assertion. Worse, it was the one that asked a question the
system had no answer to: a disclosure truncated by a customer talking over the agent is
exactly where "did the agent disclose?" stops being obvious, and neither the corpus nor the
rules took a position on it.
**Fix.** `lexicon.truncate_before_content` cuts an utterance just before the word carrying
its obligation; `Draft.barge_in` appends a customer interjection whose start time lands
*inside* the previous turn, so overlapping speech is represented rather than implied; and
`Draft.interrupted_disclosure` composes the two, deliberately not recording
`ai_disclosed_at`, so the existing derived oracle produces the MISSING label by itself.
One TRAIN family (`t_bargein_recovery`) and one HELDOUT family (`h_bargein_dropped`) carry
the new shape. 20 tests in `tests/edge_cases/test_interruptions.py` pin both the semantic
decision (a half-spoken disclosure is not a disclosure; recovering late still breaches the
window) and the mechanics (non-monotonic turn times ingest and audit cleanly, evidence
still grounds). Measured on spec-clean held-out interrupted calls: no false negatives; the
false positives that remain come from the ASR layer corrupting a *recovered* disclosure,
which is the same over-flagging direction already reported.
**Lesson for the audit log.** Feature lists need a checklist pass, not a test suite. Tests
verify what you built; only re-reading the brief catches what you did not.
