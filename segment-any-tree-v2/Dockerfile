FROM nvidia/cuda:12.1.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev python3-pip python-is-python3 git ca-certificates ninja-build libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/satv2
RUN git init && git remote add origin https://github.com/SmartForest-no/SegmentAnyTreeV2.git \
    && git fetch --depth=1 origin 40f82a84b61d8b921ef19eecc0dbeec4bb49daa2 \
    && git checkout --detach FETCH_HEAD && rm -rf .git weights && mkdir weights
RUN python -m pip install --upgrade pip wheel 'setuptools<81' \
    && python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 \
    && python -m pip install --only-binary=:all: torch_scatter==2.1.2 torch_cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.5.1+cu121.html \
    && python -m pip install spconv-cu121==2.3.8 -r requirements.txt \
    && python -m pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl \
    && python -m pip install --no-build-isolation ./libs/pointops
ENV PYTHONPATH=/opt/satv2
RUN --network=none python -B - <<'PY'
from importlib.metadata import version
import flash_attn, pointops, torch_cluster, torch_scatter, spconv.pytorch, laspy, lazrs
from segmentanytreev2.model import build_from_config
for name in ("torch", "torchvision", "flash-attn", "pointops", "torch-cluster", "torch-scatter", "spconv-cu121", "laspy", "lazrs"):
    print(name, version(name))
from pathlib import Path
# CPU-only build runner: keep the loss tensor on CPU during construction.
# Restore upstream bytes in this layer; inference uses the original CUDA path.
loss = Path("pointcept/models/losses/misc.py")
original = loss.read_bytes()
allocation = b"torch.tensor(weight).cuda()"
assert original.count(allocation) == 1
try:
    loss.write_bytes(original.replace(allocation, b"torch.tensor(weight)"))
    model, _ = build_from_config("configs/segmentanytreev2_forinstance_v3.py", flash=True)
finally:
    loss.write_bytes(original)
assert loss.read_bytes() == original
assert sum(p.numel() for p in model.parameters()) > 0
PY
CMD ["python", "-m", "segmentanytreev2.predict", "--help"]
LABEL org.opencontainers.image.title="segment-any-tree-v2" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.licenses="MIT" \
      bradleylab.model.upstream="https://github.com/SmartForest-no/SegmentAnyTreeV2" \
      bradleylab.model.task="individual tree segmentation" \
      bradleylab.model.status="experimental" \
      bradleylab.model.domain="forestry" \
      bradleylab.model.gpu="sm_90"
