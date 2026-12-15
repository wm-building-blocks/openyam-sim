# OpenYAM Sim V2.3b closed-loop eval image, built from public sources only:
#   Ubuntu 24.04 packages, Blender 4.2.3 from download.blender.org (sha256 checked), Python packages from PyPI at the
#   versions in requirements.txt, and the sim code + assets in openyam_mujoco/.
# Build (from the repo root): docker build -t openyam-sim:v23b .
# Smoke test:                 docker run --rm --gpus '"device=0"' -v "$PWD/out":/data/ziqiao/openyam_mujoco/ckpt_eval openyam-sim:v23b --smoke
# The code expects the fixed path
# /data/ziqiao/openyam_mujoco inside the container.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv ffmpeg ca-certificates curl xz-utils \
      libgl1 libglx0 libegl1 libx11-6 libxext6 libxfixes3 libxi6 libxrender1 libxxf86vm1 libxkbcommon0 \
      libsm6 libice6 libgomp1 libbsd0 \
    && rm -rf /var/lib/apt/lists/*

ARG BLENDER_VER=4.2.3
RUN mkdir -p /data/ziqiao/tools && cd /tmp \
    && curl -fsSLO https://download.blender.org/release/Blender4.2/blender-${BLENDER_VER}-linux-x64.tar.xz \
    && curl -fsSLO https://download.blender.org/release/Blender4.2/blender-${BLENDER_VER}.sha256 \
    && grep " blender-${BLENDER_VER}-linux-x64.tar.xz$" blender-${BLENDER_VER}.sha256 | sha256sum -c - \
    && tar -xJf blender-${BLENDER_VER}-linux-x64.tar.xz -C /data/ziqiao/tools \
    && mv /data/ziqiao/tools/blender-${BLENDER_VER}-linux-x64 /data/ziqiao/tools/blender \
    && rm -f /tmp/blender-${BLENDER_VER}*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /data/ziqiao/openyam_mujoco/.venv \
    && /data/ziqiao/openyam_mujoco/.venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY openyam_mujoco/ /data/ziqiao/openyam_mujoco/
COPY openyam-eval.sh /usr/local/bin/openyam-eval
RUN chmod 755 /usr/local/bin/openyam-eval && mkdir -p /data/ziqiao/openyam_mujoco/ckpt_eval

LABEL org.opencontainers.image.title="openyam-sim-v23b" \
      org.opencontainers.image.version="gripper-20261209"

WORKDIR /data/ziqiao/openyam_mujoco
ENTRYPOINT ["/usr/local/bin/openyam-eval"]
CMD ["--smoke"]
