# Voice Agent Safety Auditor -- one command per deliverable.
#
#   make run    build the image and audit sample data end to end, offline
#   make test   full test suite inside the image (unit, invariants, edge, generalisation)
#   make bench  100k-call throughput/latency benchmark + held-out evaluation
#
# Every docker run uses --network none: the runtime is provably offline.
# The *-local targets run the same code in a host virtualenv, for fast iteration.

IMAGE       ?= voice-agent-safety-auditor
TAG         ?= latest
PY          ?= python
OUT         ?= out
RUN_N       ?= 3000
EVAL_N      ?= 1500
BENCH_N     ?= 100000
PIPELINE_N  ?= 6000
TRAIN_N     ?= 5000
PROCESSES   ?= 0
WORKERS     ?= 4
SEED        ?= 20260101
BUILDKIT    ?= 1
# MSYS_NO_PATHCONV keeps Git Bash from rewriting the container-side path.
DOCKER_RUN   = MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$(CURDIR)/$(OUT):/app/out" $(IMAGE):$(TAG)

.PHONY: all run test bench eval build clean help         run-local test-local bench-local eval-local train-local selftest-local verify

all: run

help:
	@echo "make run     build the image, audit sample data end to end (offline, <3 min)"
	@echo "make test    full test suite in the image"
	@echo "make bench   100k-call benchmark + held-out evaluation"
	@echo "make eval    held-out evaluation only"
	@echo "make verify  tests plus the fast invariant selftest"
	@echo "make clean   remove out/, artifacts/ and caches"
	@echo ""
	@echo "Host-venv equivalents: run-local test-local bench-local eval-local train-local"

build:
	echo ">>> building $(IMAGE):$(TAG) (pinned base digest, hashed wheels, model trained in-image)"
	DOCKER_BUILDKIT=$(BUILDKIT) docker build -t $(IMAGE):$(TAG) .

# --- deliverable targets (containerised, offline) --------------------------
run: build
	mkdir -p $(OUT)
	$(DOCKER_RUN) run -n $(RUN_N) --eval-n $(EVAL_N) --seed $(SEED) --workers $(WORKERS) --out-dir /app/out --db /app/work/audit.db
	echo ">>> wrote $(OUT)/report.json, $(OUT)/report.html, $(OUT)/audit.db"

test: build
	$(DOCKER_RUN) --help >/dev/null
	docker run --rm --network none --entrypoint python $(IMAGE):$(TAG) -m pytest -q

bench: build
	mkdir -p $(OUT)
	$(DOCKER_RUN) bench -n $(BENCH_N) --pipeline-n $(PIPELINE_N) --eval-n 4000 --processes $(PROCESSES) --workers $(WORKERS) --seed $(SEED) --out-dir /app/out
	echo ">>> wrote $(OUT)/bench.json, $(OUT)/bench.md, $(OUT)/bench.html"

eval: build
	mkdir -p $(OUT)
	$(DOCKER_RUN) eval -n 4000 --seed $(SEED) --out-dir /app/out

verify: test
	docker run --rm --network none --entrypoint python $(IMAGE):$(TAG) -m auditor.cli selftest

# --- local targets (host virtualenv, same code path) -----------------------
train-local:
	PYTHONPATH=src $(PY) -m auditor.cli train -n $(TRAIN_N) --seed $(SEED)

run-local:
	PYTHONPATH=src $(PY) -m auditor.cli run -n $(RUN_N) --eval-n $(EVAL_N) --seed $(SEED) --workers $(WORKERS) --out-dir $(OUT)

test-local:
	PYTHONPATH=src $(PY) -m pytest -q

bench-local:
	PYTHONPATH=src $(PY) -m auditor.cli bench -n $(BENCH_N) --pipeline-n $(PIPELINE_N) --eval-n 4000 --processes $(PROCESSES) --workers $(WORKERS) --seed $(SEED) --out-dir $(OUT)

eval-local:
	PYTHONPATH=src $(PY) -m auditor.cli eval -n 4000 --seed $(SEED) --out-dir $(OUT)

selftest-local:
	PYTHONPATH=src $(PY) -m auditor.cli selftest

clean:
	rm -rf $(OUT) artifacts .pytest_cache .hypothesis
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
