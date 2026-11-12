# Reference GPU render worker for the caption engine (docs/INTEGRATION.md, "Worker").
#
#   docker build -t magic-hour-worker .
#   docker volume create mh-models
#   docker run --rm -v mh-models:/models magic-hour-worker python -m magic_hour_subtitles.api provision
#   docker run --rm --gpus all -v mh-models:/models magic-hour-worker            # worker-check.v1
#   docker run --rm --gpus all -v mh-models:/models -v mh-cache:/cache -v "$PWD/jobs:/jobs" \
#       magic-hour-worker python -m magic_hour_subtitles.api render /jobs/request.json
#
# Weights are not baked in: they live on the /models volume, provisioned once
# at their pinned revisions. The engine is installed as a wheel, so fonts whose
# license is pending (Pastor, Overdrive) are left out and `check` reports those
# templates unavailable.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    MAGIC_HOUR_MODELS_DIR=/models HF_HOME=/models/huggingface \
    MAGIC_HOUR_CACHE_DIR=/cache MAGIC_HOUR_VISION_CACHE_DIR=/cache/vision_analyses \
    MAGIC_HOUR_TMP_DIR=/scratch

# python3-dev and build-essential build sam2's package (its CUDA extension is skipped).
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

WORKDIR /build
# The versions CI and local renders are verified against.
COPY .github/ci-constraints.txt constraints.txt
RUN pip install -c constraints.txt torch torchvision --index-url https://download.pytorch.org/whl/cu124
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE ./
COPY assets/fonts assets/fonts
COPY assets/models/face_detection_yunet_2023mar.onnx assets/models/
COPY magic_hour_subtitles magic_hour_subtitles
RUN pip install -c constraints.txt ".[speaker-voices]" "timm>=1.0" "einops>=0.8" "kornia>=0.8" \
    && SAM2_BUILD_CUDA=0 pip install --no-build-isolation sam2==1.1.0 \
    && rm -rf /build

# Outside the source tree, so the installed wheel is what runs.
WORKDIR /work
VOLUME ["/models", "/cache", "/scratch"]
CMD ["python", "-m", "magic_hour_subtitles.api", "check"]
