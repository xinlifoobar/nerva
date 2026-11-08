# CUDA devel image so the `inference` crate can build and run GPU code inside the
# container. 12.8 needs an NVIDIA driver >= 570 on the host.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

# The Ubuntu 24.04 image ships an `ubuntu` user with UID 1000. Remove it so the
# common-utils feature can create `vscode` with UID 1000 instead.
RUN userdel -r ubuntu 2>/dev/null || true

RUN apt-get update \
    && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends build-essential pkg-config python3-venv curl ca-certificates openssh-server \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face CLI (`hf`) for downloading model weights. Installed in its own venv
# because Ubuntu 24.04 blocks system-wide pip installs (PEP 668).
RUN python3 -m venv /opt/hf \
    && /opt/hf/bin/pip install --no-cache-dir "huggingface_hub>=2,<3" \
    && ln -s /opt/hf/bin/hf /usr/local/bin/hf
