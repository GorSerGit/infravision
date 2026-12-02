FROM python:3.11-slim-trixie
WORKDIR /app
ARG WITH_ML=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    INFRAVISION_DEVICE=cpu HF_HUB_OFFLINE=1 YOLO_AUTOINSTALL=false \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
COPY requirements.txt requirements-ml.txt ./
RUN if [ "$WITH_ML" = 1 ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
      && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0+cpu torchvision==0.23.0+cpu \
      && pip install --no-cache-dir -r requirements-ml.txt; \
    else pip install --no-cache-dir -r requirements.txt; fi
COPY app.py store.py ingest.py pipeline.py model_adapter.py supplier_runtime.py demo_data.py schema.sql ./
COPY static/ static/
RUN python demo_data.py
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
