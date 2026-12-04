# ---------------------------------------------------------------------------
# Voice Agent Safety Auditor
#
# Reproducibility contract:
#   * base image pinned by digest, not by tag
#   * every Python dependency pinned by version AND hash (requirements.lock),
#     installed with --require-hashes --no-deps so pip cannot resolve anything
#     it was not told about
#   * the Tier 1 model artifact is TRAINED during the build, from the seeded
#     synthetic generator. Nothing is downloaded at build time beyond the
#     hashed wheels, and nothing at all is downloaded at run time.
#   * `make run` executes the container with --network none to prove it.
# ---------------------------------------------------------------------------
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Dependencies first: this layer is cached across source edits.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock \
    && pip check \
    && python -c "import pydantic, yaml, numpy, scipy, sklearn, joblib; print('deps ok')"

COPY pyproject.toml Makefile README.md SUBMISSION.md DECISIONS.md AI_LOG.md ./
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

# Train the Tier 1 artifact into the image. PYTHONHASHSEED is fixed above and
# the generator is seeded, so the artifact is byte-reproducible for a given
# dependency set.
RUN python -m auditor.cli train -n 5000 --model artifacts/tier1_model.joblib \
    && python -m auditor.cli selftest --model artifacts/tier1_model.joblib

# Run as an unprivileged user.
# /app/out is the published output path (usually a bind mount); /app/work is
# container-local scratch for the audit store, because SQLite's write path over
# a host-filesystem bind mount costs several times the audit itself.
RUN useradd --create-home --uid 10001 auditor \
    && mkdir -p /app/out /app/work /app/.pytest_cache /app/.hypothesis \
    && chown -R auditor:auditor /app/out /app/work /app/artifacts \
        /app/.pytest_cache /app/.hypothesis
USER auditor

ENTRYPOINT ["python", "-m", "auditor.cli"]
CMD ["run"]
