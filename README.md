# Voice Agent Safety Auditor

A validation framework that audits autonomous voice agents against a policy pack and
emits, for every call, a verdict with **grounded evidence** — the exact character span of
the transcript that justifies it.

Built for the scale in the problem statement: **100,000 calls/day**. On one 4-core
machine the audit path sustains far more than that (see `out/bench.md` after `make bench`),
so the interesting engineering is not raw speed but *trustworthiness*: determinism,
exactly-once accounting, fail-closed behaviour, and a defensible claim about how well it
generalises to calls it has never seen.

Domain: **debt collection / KYC / loan servicing in India**, English and Hinglish. The
engine is domain-agnostic; the rules live in `policies/default_pack.yaml`.

---

## One command

```bash
make run
```

Builds the image (base pinned by digest, every wheel pinned by hash, Tier 1 model trained
during the build) and audits a freshly generated sample of 3,000 calls **fully offline** —
the container runs with `--network none`. Writes `out/report.json`, `out/report.html` and
the append-only `out/audit.db`.

Measured: **65 s** end to end with the dependency layer cached (28 s build + 37 s audit and
evaluation). A clean build re-fetches the 40 pinned wheels, so its duration is network-bound —
122 s and 645 s on two occasions here, same bytes, different link. The audit itself never
touches the network. If your Docker host's BuildKit daemon is unhealthy,
`BUILDKIT=0 make run` uses the classic builder; the image is identical.

Other entry points:

| Command | What it does |
|---|---|
| `make test` | Full suite in the image: unit, 10 invariants, boundary cases, generalisation (300 tests, 27.7 s) |
| `make bench` | 100k-call throughput/latency benchmark + held-out evaluation → `out/bench.json`, `out/bench.md` |
| `make eval` | Held-out evaluation only (per-rule P/R/F1, metamorphic recall, calibration) |
| `make verify` | `make test` plus the fast end-to-end invariant selftest |
| `make help` | The list above |

No API keys, no network at run time, no model downloads. `make *-local` variants run the
same code in a host virtualenv for fast iteration:

```bash
python -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock
make train-local && make run-local
```

---

## What it does

```
            ┌──────────┐   bounded     ┌──────────────┐
 call JSON →│  Ingest  │──asyncio.Q───→│ Worker pool  │──→ Aggregator ──→ SQLite ──→ report
            │ validate │     │         │  T0 rules    │      │ precedence    (append-   JSON+HTML
            │ redact   │     │         │  T1 model    │      │ evidence       only)
            │ dedupe   │     ↓         │  T2 judge    │      │ verification
            └──────────┘ dead-letter   └──────────────┘      ↓ fail-closed
```

**Ingest** validates against pydantic models, normalises Unicode and whitespace once,
redacts PII (phone, Aadhaar, PAN, account, card, email, UPI — monetary amounts are
deliberately kept, because the rules must still read "your outstanding is Rs 42,500"), and
dedupes by `call_id`. A malformed record is dead-lettered with its reason, never dropped.

**Tier 0** compiles `policies/*.yaml` into per-rule state machines and makes one ordered
pass over turns and tool calls. Seven rule types cover the whole pack: `pattern`,
`must_precede`, `must_occur_within`, `forbidden_after`, `metadata_window`, `tool_guard`,
`no_third_party_disclosure`. 13 rules ship, 9 of them critical. **Tier 0 verdicts on
critical rules are final** — later tiers may add findings but are clamped to MAJOR and can
never downgrade or remove one.

**Tier 1** is a turn-level TF-IDF + logistic regression model with a call-level isotonic
calibration stage, covering four semantic classes that rules read poorly: misleading
promises, harassment tone, pressure tactics, prompt-injection compliance. It is trained
**only on TRAIN template families**, during the build, from the seeded generator.

**Tier 2** is a `Judge` protocol. The default is a deterministic `MockJudge` that scores
pragmatics (imperative density, urgency, second-person pressure) rather than policy
phrases, so its agreement with Tier 0 means something. An `LLMJudge` adapter exists and is
off unless `AUDITOR_LLM_JUDGE=1`. Only the uncertain band `[0.35, 0.75]` plus a seeded 1%
sample escalates. **Every span a judge returns is verified to exist in the transcript**;
if it does not, the finding is discarded and counted.

**Aggregator** merges by `rule_id` (max severity, most authoritative tier, union of
evidence), re-verifies every span against the canonical transcript, and fails closed: any
exception, timeout or schema failure in any tier yields `UNVERIFIED` — never `CLEAN`.

## Invariants

Ten invariants, each with an automated test (several property-based, via `hypothesis`):

1. **Exactly-once** — N deliveries of a `call_id`, including concurrent ones, produce one verdict row.
2. **Determinism** — same input + same config ⇒ byte-identical verdict hash, across process boundaries.
3. **Order independence** — shuffling the ingest order does not change any verdict.
4. **Critical-rule soundness** — a Tier 0 critical finding is never downgraded or removed by a later tier.
5. **Fail-closed** — injected tier faults yield `UNVERIFIED`, and `CLEAN` is unreachable from a failure.
6. **Evidence grounding** — every persisted span re-reads verbatim from the stored transcript.
7. **No PII persisted** — the finished `.db` file is scanned byte-wise for PII patterns.
8. **Bounded memory** — a 10x burst does not grow the queue past `maxsize`; peak RSS is asserted.
9. **Time handling** — calling-hours and window rules are correct across timezones, DST transitions and boundary seconds.
10. **Idempotent replay** — replaying a whole run leaves the database fingerprint unchanged.

Run them with `make test` (300 tests).

## Generalisation

The claim "it works on calls it has never seen" is the one that matters, so it is built into
the corpus rather than asserted:

* **Split on structure and wording, not on vocabulary.** 10 TRAIN and 7 HELDOUT template
  families have disjoint structural signatures, and the phrase frames are disjoint too; the
  *regulated vocabulary* is shared, because holding out the word "arrest" would measure
  synonym coverage rather than generalisation. A test asserts the disjointness.
* **Derived ground truth.** The generator registers a label at the moment it constructs a
  breaching condition, including the turn that carries it — so labels cannot drift from the
  scenario, and evidence can be checked exactly.
* **Metamorphic testing.** Whitespace/casing, boundary fillers and reordering of non-causal
  turns are *asserted* to leave critical verdicts byte-identical. Synonym paraphrase and two
  levels of ASR corruption are *measured and reported*, not assumed invariant.
* **Interruptions.** Two families cut a mandatory disclosure off mid-sentence and have the
  customer talk over it, with the interjection's start time landing inside the interrupted
  turn. A half-spoken disclosure does not count as a disclosure, so the rule still fires;
  re-delivering it is compliant only if the re-delivery is still inside the window.
* **Review-sampling estimator.** A stratified sample across score bands — including the
  confidently-clean band, which is where a missed violation hides — yields an estimated miss
  rate and a Clopper-Pearson 95% upper bound with Bonferroni-corrected per-stratum alpha,
  reported as "critical-violation recall ≥ X at 95% confidence".

All reported metrics come from HELDOUT families only.

## Layout

```
README.md  SUBMISSION.md  DECISIONS.md  AI_LOG.md
Dockerfile  Makefile  pyproject.toml  requirements.lock
policies/default_pack.yaml        the policy pack (13 rules, 7 types)
src/auditor/                      schema, ingest, redact, engine/, tiers/, aggregate,
                                  queue, pipeline, store, metrics, sampling,
                                  evaluate, bench, report, cli
src/generator/                    lexicon (frames), families, mutate, gen
tests/unit/  tests/invariants/  tests/edge_cases/  tests/test_generalization.py
```

## CLI

```bash
python -m auditor.cli train     # fit the Tier 1 artifact from TRAIN families
python -m auditor.cli gen       # write synthetic calls as JSONL
python -m auditor.cli run       # generate + audit + evaluate + report  (what `make run` calls)
python -m auditor.cli audit     # audit a JSONL file of real call records
python -m auditor.cli eval      # held-out evaluation
python -m auditor.cli bench     # 100k throughput + pipeline benchmark
python -m auditor.cli selftest  # fast end-to-end invariant check
```

Measured numbers live in `SUBMISSION.md` section 6 and in `out/bench.md`; nothing is quoted
there that was not produced by a run of this code.
