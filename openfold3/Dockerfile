# openfold3 — fully open biomolecular structure prediction (Apache-2.0)
#
# AlphaFold3-architecture co-folding of proteins, nucleic acids and ligands from
# the AlQuraishi Lab and the OpenFold consortium. Unlike AlphaFold 3, both the
# code AND the model parameters are Apache-2.0, so there is no use restriction
# to carry and no weight gate to clear.
#
# Upstream:  https://github.com/aqlaboratory/openfold-3  (tag 0.5.1, 2026-10-28)
# Weights:   OpenFold3 parameter sets, Apache-2.0, resolved at inference time
# License:   Apache-2.0 for code AND parameters — academic and commercial use.
#
# Build strategy. Upstream manages the ENTIRE dependency tree — CUDA toolkit,
# cuDNN, CUTLASS, PyTorch, DeepSpeed, cuEquivariance — with pixi from
# conda-forge, and ships docker/Dockerfile.pixi to build it. This recipe follows
# that supported path rather than re-deriving the stack on an nvidia/cuda base:
# `pixi install --frozen` installs exactly what pixi.lock pins, so the image is
# reproducible from upstream's own lockfile and survives upstream updates.
#
# Deviation from upstream's file, and the only one: upstream COPYs its working
# tree into the build, which assumes the repo itself is the build context. This
# repo's context is openfold3/, so the `source` stage clones the pinned tag and
# the later stages copy from it. The stage structure, environment name, pixi
# version and activation mechanism are upstream's.

ARG BASE_IMAGE=ubuntu:22.04
ARG PIXI_VERSION=v0.85.0
# openfold3-cuda12 is the CUDA 12 conda environment. Upstream's own support
# matrix (pixi.toml) records A100+cuda12 as "works" and H100+cuda12 as "to
# test", so the H100 result that Compute2 gives us is new information, not a
# reproduction of a published one. Recorded in SMOKE.md, not asserted here.
ARG PIXI_ENV=openfold3-cuda12
ARG OPENFOLD3_VERSION=0.5.1

# === Source stage: the pinned upstream tree ===
FROM ${BASE_IMAGE} AS source
ARG OPENFOLD3_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${OPENFOLD3_VERSION}" \
        https://github.com/aqlaboratory/openfold-3.git /src \
    && rm -rf /src/.git

# === Builder stage: resolve the pixi environment ===
FROM ${BASE_IMAGE} AS builder
ARG PIXI_VERSION
ARG PIXI_ENV

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libaio-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} bash
ENV PATH="/root/.pixi/bin:${PATH}"

# Manifest first so the expensive solve is cached independently of source edits.
WORKDIR /opt/pixi-project
COPY --from=source /src/pixi.toml /src/pixi.lock /src/pyproject.toml ./
COPY --from=source /src/openfold3/__init__.py ./openfold3/

# The cuda12 environment declares a `cuda` system requirement that pixi
# validates against the host's virtual packages, which no GPU-less builder
# satisfies. CONDA_OVERRIDE_CUDA advertises a matching version; --frozen means
# the installed set still comes verbatim from pixi.lock.
RUN CONDA_OVERRIDE_CUDA=12.0 pixi install --frozen -e ${PIXI_ENV}

# === Runtime stage ===
FROM ${BASE_IMAGE} AS devel
ARG PIXI_VERSION
ARG PIXI_ENV
ARG OPENFOLD3_VERSION

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libaio-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} bash
ENV PATH="/root/.pixi/bin:${PATH}"

WORKDIR /opt/pixi-project
COPY --from=source /src/pixi.toml /src/pixi.lock /src/pyproject.toml ./
COPY --from=builder /opt/pixi-project/.pixi/envs/${PIXI_ENV} ./.pixi/envs/${PIXI_ENV}

# Caches that pixi activation points env vars at (TRITON_CACHE_DIR,
# TORCH_EXTENSIONS_DIR). DeepSpeed compiles its async-I/O extension at runtime.
RUN mkdir -p ./.pixi/envs/${PIXI_ENV}/caches/triton \
             ./.pixi/envs/${PIXI_ENV}/caches/torch_extensions

RUN CONDA_OVERRIDE_CUDA=12.0 \
        pixi shell-hook -e ${PIXI_ENV} -s bash > /opt/activate.sh

# Pyxis/enroot does NOT run an image's ENTRYPOINT when srun is given a command,
# so on Compute2 the entrypoint below never fires and nothing from the pixi
# environment is on PATH. Putting the activation in /etc/profile.d means any
# `bash -lc` invocation — which is how this repo's images are driven under srun —
# activates it, while the ENTRYPOINT still covers `docker run`. A non-login
# shell must still source /opt/activate.sh itself.
RUN printf '%s\n' 'source /opt/activate.sh' > /etc/profile.d/10-openfold3.sh \
    && chmod 0644 /etc/profile.d/10-openfold3.sh

# Enroot's nvidia hook keys on these, and it runs before the container exists,
# so they must be baked in — passing NVIDIA_VISIBLE_DEVICES on `srun --export`
# does NOT enable it (verified, job 5228799: cuda available False and
# libcuda.so.1 absent, which is the driver library the hook injects).
#
# GPU images built on an nvidia/cuda or pytorch base inherit these; the ones
# here on a plain base set them by hand, as 17 of this repo's Dockerfiles do.
# This image is on a plain ubuntu base with pixi supplying the CUDA toolkit
# from conda-forge, so the toolkit is present while the driver interface is
# not, and torch imports cleanly and then sees no device.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENV KMP_AFFINITY=none
# 8.0 A100, 9.0 H100 — upstream's list, kept verbatim.
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
# Compute2 bind-mounts $HOME into the container, so without this a stale
# ~/.local/lib/python3.*/site-packages shadows the image's own packages.
ENV PYTHONNOUSERSITE=1
ENV OPENFOLD3_VERSION=${OPENFOLD3_VERSION}

WORKDIR /opt/openfold3
COPY --from=source /src /opt/openfold3
RUN bash -c "source /opt/activate.sh && pip install --no-deps --editable ."

# Build-time check. Kept in its own file rather than inlined: the check needs
# three levels of quoting (Dockerfile, bash -c, python -c) to sit on one RUN
# line, which is a silent-failure risk for no gain. See build_check.py for what
# a GPU-less, network-free runner can and cannot decide.
COPY build_check.py /opt/build_check.py
RUN bash -c "source /opt/activate.sh && python /opt/build_check.py"

# The same check through a LOGIN shell, which is how srun drives this image and
# the one path the check above does not exercise. A build that passes the line
# above and fails this one is an image whose environment activates only under
# `docker run` — which is precisely how the first Compute2 attempt failed, with
# `setup_openfold: command not found`.
RUN bash -lc 'command -v run_openfold && command -v setup_openfold'

ENTRYPOINT ["/bin/bash", "-c", "source /opt/activate.sh && exec \"$@\"", "--"]

LABEL org.opencontainers.image.title="openfold3" \
      org.opencontainers.image.description="OpenFold3 — fully open AlphaFold3-architecture biomolecular structure prediction; pixi-locked CUDA 12 stack from upstream 0.5.1; A100/H100" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.documentation="https://github.com/bradleylab/ml-containers/blob/main/openfold3/README.md" \
      org.opencontainers.image.version="v1" \
      org.opencontainers.image.vendor="bradleylab" \
      org.opencontainers.image.licenses="Apache-2.0" \
      bradleylab.model.upstream="https://github.com/aqlaboratory/openfold-3" \
      bradleylab.model.task="biomolecular structure prediction" \
      bradleylab.model.sensor="biomolecular-sequence" \
      bradleylab.model.status="experimental" \
      bradleylab.model.weights.source="OpenFold3 parameters (Apache-2.0, ungated; resolved at inference time)" \
      bradleylab.build.openfold3_version="${OPENFOLD3_VERSION}" \
      bradleylab.build.pixi_version="${PIXI_VERSION}" \
      bradleylab.build.pixi_env="${PIXI_ENV}"
