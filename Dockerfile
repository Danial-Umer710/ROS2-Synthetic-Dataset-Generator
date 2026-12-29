# Generate, split, train and test in one image. The ControlNet stage is not included.
# Plain Ubuntu base: nvidia/cuda 12.1+ images may refuse to start with driver 529.04.
# 24.04 is pinned because it ships Python 3.12 (ubuntu:latest does not).
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/opt/ultralytics \
    YOLO_AUTOINSTALL=false

# Python, plus the system libraries needed by Blender and opencv-python.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils python3.12 python3.12-venv \
        libgl1 libegl1 libglib2.0-0t64 libgomp1 \
        libx11-6 libxext6 libxrender1 libxxf86vm1 libxfixes3 libxi6 \
        libxkbcommon0 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/ultralytics

# Official Blender 4.3.2. The hash is from
# https://download.blender.org/release/Blender4.3/blender-4.3.2.sha256
ARG BLENDER_SHA256=4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6
RUN curl -fSL --retry 3 -o /tmp/blender.tar.xz \
        https://download.blender.org/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir /opt/blender \
    && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && blender -b --version

# CUDA 12.1 PyTorch wheels first, then the pinned project requirements.
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -c "import torch, cv2; assert torch.__version__ == '2.5.1+cu121'" \
    && pip freeze > /opt/pip-freeze.txt

# Code and meshes only. Datasets, weights and results are mounted at run time.
WORKDIR /app
COPY blender/ blender/
COPY scripts/ scripts/
COPY stl_models/ stl_models/
CMD ["bash"]
