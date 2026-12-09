# U-Net (PyTorch): same base image and same pinned versions as the YOLO26 pipeline
# (sandbox_yolo26/Dockerfile), so that latency, memory, parameters and GFLOPs
# are measured with the same software stack for every architecture.
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System dependencies and Python 3.11
RUN apt-get update && apt-get install -y \
    software-properties-common \
    wget \
    git \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3.11-distutils \
    && rm -rf /var/lib/apt/lists/*

RUN wget https://bootstrap.pypa.io/get-pip.py && \
    python3.11 get-pip.py && \
    rm get-pip.py

RUN ln -s /usr/bin/python3.11 /usr/bin/python

WORKDIR /workspace

# Pinned versions (reproducibility):
# - torch/torchvision/torchaudio: identical to YOLO26 (kernels and determinism);
# - optuna: version used in the U-Net HPO (the Phase 3 checkpoint refuses to resume
#   a search under another version);
# - ultralytics-thop: same GFLOPs count as YOLO26;
# - pandas/scipy/matplotlib/opencv: evaluation, report and notebooks.
RUN pip install --upgrade pip && \
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121 && \
    pip install \
        numpy==2.3.5 \
        optuna==5.0.0 \
        ultralytics-thop==2.0.18 \
        opencv-python-headless==4.13.0.92 \
        scipy==1.17.1 \
        pandas==3.0.1 \
        matplotlib==3.10.8 \
        psutil==7.2.2 \
        pyyaml \
        jupyterlab

COPY . /workspace

CMD ["/bin/bash"]
