FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/

# Download fine-tuned checkpoints and base encoder/OCR caches at build time for offline inference
RUN TRANSFORMERS_OFFLINE=0 python -c "\
from huggingface_hub import snapshot_download; \
from sentence_transformers import SentenceTransformer; \
from rapidocr_onnxruntime import RapidOCR; \
snapshot_download('YOUR_HF_USER/sciegqa-checkpoints', local_dir='/app/checkpoints'); \
SentenceTransformer('BAAI/bge-base-en-v1.5'); \
RapidOCR()"

ENTRYPOINT ["python", "-m", "src.inference.predict"]