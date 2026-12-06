# Reproducible ML environment for XAI-Trust v2 (CPU only).
# Copied from templates/Dockerfile.ml (P00.8); only change: also COPY tools/ (tests import tools.env_fingerprint).
# Build:  docker build -f Dockerfile.ml -t xai-trust-ml:v2 .
# Run:    docker run --rm -v "$PWD":/work xai-trust-ml:v2 python -m pytest -q tests
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential && rm -rf /var/lib/apt/lists/*
# Node.js >= 20 for the Python-vs-chaincode Merkle cross-check (tests/test_ebar_fixtures.py); binary only, no npm needed
COPY --from=node:22-slim /usr/local/bin/node /usr/local/bin/node
WORKDIR /work
COPY requirements-lock.txt .
# torch CPU wheels live on a separate index; keep the same torch version as the lock file.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
COPY src/ src/
COPY tests/ tests/
COPY tools/ tools/
ENV PYTHONPATH=/work/src
CMD ["python", "-m", "pytest", "-q", "tests"]
