FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ARG HF_REPO

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --default-timeout=300 --retries=10 -r requirements.txt "transformers>=5.0.0" "Brotli>=1.2.0"

# Download fine-tuned checkpoints using BuildKit secret (never stored in image layers)
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token)" TRANSFORMERS_OFFLINE=0 python -c "\
import importlib, importlib.util, os, torch; \
assert torch.__version__, 'PyTorch unavailable'; \
from huggingface_hub import snapshot_download; \
from sentence_transformers import SentenceTransformer; \
snapshot_download(os.environ['HF_REPO'], local_dir='/app/checkpoints', token=os.environ.get('HF_TOKEN') or None); \
SentenceTransformer('BAAI/bge-base-en-v1.5'); \
(importlib.import_module('rapidocr') if importlib.util.find_spec('rapidocr') else importlib.import_module('rapidocr_onnxruntime')).RapidOCR()"

COPY configs/ ./configs/
COPY src/ ./src/

EXPOSE 7860
ENTRYPOINT ["python", "-m", "src.inference.predict"]