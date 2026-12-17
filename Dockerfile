FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MUJOCO_GL=egl

WORKDIR /app
COPY pyproject.toml README.md AGENTS.md LICENSE ./
COPY config ./config
COPY openbiped ./openbiped
COPY description ./description
COPY hardware ./hardware
COPY sim ./sim
COPY control ./control
COPY learning ./learning
COPY perception ./perception
COPY hal ./hal
COPY cognitive ./cognitive
COPY viz ./viz
COPY cad ./cad
COPY scripts ./scripts

RUN pip install --no-cache-dir -e .

EXPOSE 8765 8770

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD openbiped doctor || exit 1

CMD ["openbiped", "studio", "--host", "0.0.0.0", "--port", "8765"]
