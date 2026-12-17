FROM python:3.12-slim

WORKDIR /app

# Default: CPU torch and the dev extra (api, ui, notebook, CI-like tests).
# The GPU `vlm` service builds the same file with a CUDA wheel index and the `vlm` extra:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu130  EXTRAS=dev,vlm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG EXTRAS=dev

RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX}

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir -e ".[${EXTRAS}]"

CMD ["scenario-miner", "serve", "--host", "0.0.0.0", "--port", "8000"]
