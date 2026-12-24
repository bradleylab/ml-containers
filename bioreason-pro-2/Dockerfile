# BioReason-Pro-2 (9B) — protein function prediction with multimodal reasoning.
#
# Upstream: https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2
# License: MIT for the code. The released checkpoints are OpenMDW-1.1 and are
#          NOT baked into this image; they are staged on Storage3 and mounted.
#
# This image builds ONLY upstream's inference environment (its "brp-eval").
# Upstream ships two environments that pin different torch and transformers
# versions and cannot coexist in one interpreter; the training one additionally
# needs flash-attn compiled against nvcc. Inference needs neither, so there is
# no flash-attn and no training stack here. That is a deliberate narrowing to
# what this container is for, not an omission — adding flash-attn means a long
# and fragile source build for a dependency inference never imports.

FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04

# Pinned to a commit: upstream publishes no tags.
ARG BIOREASON_COMMIT=49ce209fb66f63bb9dcd5f2632c5df54d7ad93c6
ARG ESM_VERSION=3.4.0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Ubuntu 24.04 already provides Python 3.12, which is the floor upstream's
# pyproject declares (requires-python >=3.12).
# gcc is a run-time requirement, not a build one: vllm's Triton backend compiles
# a small CUDA utility module on the first kernel launch, and the nvidia/cuda
# "runtime" base ships no compiler. Without it inference dies at start with
# "Failed to find C compiler" (verified on an H100, job 5236668). Triton carries
# its own cuda.h and the libc headers are already here, so gcc alone closes it —
# the far larger "devel" base is not needed.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3 python3-venv python3-dev ca-certificates gcc \
    && rm -rf /var/lib/apt/lists/*

# A venv rather than --break-system-packages: 24.04 marks the system
# interpreter externally managed (PEP 668), and overriding that puts pip's
# packages where apt also writes.
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN git clone --filter=blob:none https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2.git /opt/bioreason \
    && cd /opt/bioreason \
    && git checkout ${BIOREASON_COMMIT} \
    && rm -rf .git

# Order matters and is upstream's own: esm first with --no-deps, because esm
# 3.4.0 pins torch 2.11 and transformers<5, which the inference stack does not
# meet. --no-deps strips those; the dependencies actually needed are re-declared
# in upstream's pyproject, so the eval install below supplies them.
RUN pip install --upgrade pip \
    && pip install esm==${ESM_VERSION} --no-deps \
    && pip install -e "/opt/bioreason[eval]"

# GO-GPT is a second package inside the same repository. Its requirements are
# lower bounds only, so it cannot pull the pinned eval stack backwards.
RUN pip install -e /opt/bioreason/gogpt

# $HOME is bind-mounted into containers on Compute2, so a stale ~/.local would
# otherwise shadow these packages.
ENV PYTHONNOUSERSITE=1 \
    HF_HOME=/opt/hf-cache \
    BIOREASON_COMMIT=${BIOREASON_COMMIT}

WORKDIR /opt/bioreason

COPY build_check.py /opt/build_check.py
RUN python /opt/build_check.py

LABEL org.opencontainers.image.title="bioreason-pro-2" \
      org.opencontainers.image.description="BioReason-Pro-2 9B — protein function prediction with multimodal reasoning; upstream inference stack (vLLM 0.27.1, transformers 5.15.1, ESM 3.4.0); H100/A100, fits one 80 GB card" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.documentation="https://github.com/bradleylab/ml-containers/blob/main/bioreason-pro-2/README.md" \
      org.opencontainers.image.version="v1" \
      org.opencontainers.image.vendor="bradleylab" \
      org.opencontainers.image.licenses="MIT AND LicenseRef-OpenMDW-1.1" \
      bradleylab.model.status="experimental" \
      bradleylab.model.upstream="https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2" \
      bradleylab.model.gpu="required" \
      bradleylab.model.licence.note="code MIT; weights (nvidia/BioReason-Pro-2-9B-RL and -9B-SFT) OpenMDW-1.1, which grants use of the model materials without restriction subject to a patent-retaliation termination clause and leaves third-party rights clearing to the user. Weights are ungated but NOT baked in. Inference also pulls three further models at run time, staged rather than fetched in-job: wanglab/gogpt-v2 (MIT), its ESM2 encoder, and ESM3 biohub/esm3-sm-open-v1 — the esm PyPI package is MIT (Chan Zuckerberg Biohub) but that weights repo DECLARES NO LICENSE on the Hub, verified 2026-12-23. The GO embeddings dataset wanglab/bioreason-pro-go-embeddings is Apache-2.0."
