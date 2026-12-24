# jepa-dna — genomic foundation model with a joint-embedding predictive objective
#
# NVIDIA's JEPA-DNA trains a target encoder on top of an existing DNA encoder
# (DNABERT-2, HyenaDNA or Nucleotide Transformer v3) with a joint-embedding
# predictive objective alongside generative pretraining, so the representation
# carries global functional structure and not only local nucleotide patterns.
#
# Upstream:  https://github.com/NVIDIA-BioNeMo/JEPA-DNA  (no tags; commit pinned)
# Benchmark: https://github.com/NVIDIA/GFMBench-api        (tag v1.0.1)
# Weights:   https://huggingface.co/collections/nvidia/jepa-dna
# License:   code Apache-2.0; WEIGHTS NVIDIA One-Way Non-Commercial.
#
# Licensing — read before using an output commercially. The code here is
# Apache-2.0, but every released checkpoint is under the NVIDIA One-Way
# Noncommercial License. That is why no weights are baked into this image: it
# is published to a public registry, and a restricted checkpoint must not ride
# along in it. Mount the checkpoint at run time from Storage3 instead.
#
# Two trees, not one. JEPA-DNA's only documented entry point is
# jepa_dna/run_benchmark.py, which imports gfmbench_api from a SIBLING CHECKOUT
# rather than an installed package — upstream's README is explicit that
# GFMBench-api is "not installed as a pip package". Both trees are therefore
# cloned and put on PYTHONPATH, which is upstream's own instruction, not a
# workaround.
#
# Python version — a deliberate divergence from upstream. The README says to
# create a conda env with python=3.10, but the same repo's requirements.txt pins
# numpy==2.3.4, and numpy 2.3 requires Python >=3.11. Upstream's two
# instructions cannot both be satisfied, so this image follows the pin rather
# than the prose and the build check asserts >=3.11 so the conflict can never
# resolve silently to an older numpy.

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# JEPA-DNA publishes no tags, so the pin is a commit. GFMBench-api does, and
# v1.0.1 (2026-10-11) postdates this JEPA-DNA commit (2026-07-21); that the two
# are API-compatible is checked by importing both below, not assumed.
ARG JEPA_DNA_COMMIT=99e443341646e7cce3663f6a5a333cf421f24061
ARG GFMBENCH_TAG=v1.0.1
# The torch the base image ships. Asserted by the build check so that a
# requirement which quietly pulls a different torch — and with it a different
# CUDA build — fails the build instead of shipping.
ARG BASE_TORCH_VERSION=2.6.0
ENV JEPA_DNA_COMMIT=${JEPA_DNA_COMMIT} \
    GFMBENCH_TAG=${GFMBENCH_TAG} \
    BASE_TORCH_VERSION=${BASE_TORCH_VERSION}

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/NVIDIA-BioNeMo/JEPA-DNA.git /opt/jepa-dna \
    && cd /opt/jepa-dna \
    && git checkout --quiet "${JEPA_DNA_COMMIT}" \
    && rm -rf .git

RUN git clone --depth 1 --branch "${GFMBENCH_TAG}" \
        https://github.com/NVIDIA/GFMBench-api.git /opt/gfmbench-api \
    && rm -rf /opt/gfmbench-api/.git

# requirements.txt is fully pinned, torch==2.6.0 included, which the base image
# already satisfies. flash-attn is deliberately absent: upstream marks it
# "(Optional, for DNABERT-2 with flash attention)", and building it from source
# costs more CI time than the attention path saves. DNABERT-2 runs without it.
#
# THE TWO REQUIREMENT SETS CONFLICT. JEPA-DNA pins numpy==2.3.4; GFMBench-api
# v1.0.1 pins numpy==1.26.4 at line 2 of basic_requirements.txt. The pins are
# exact and mutually exclusive, so whichever is installed last simply wins, and
# nothing in either repository says which is intended. GFMBench goes first here
# so the model this image exists to run keeps its own pin; the build check then
# asserts numpy 2.3.4, which is what makes the resolution explicit rather than
# an accident of ordering. Consequence, recorded in the README: a GFMBench
# benchmark run in this image executes against numpy 2.3.4, not the 1.26.4 the
# harness pins, so its numbers are not a faithful reproduction of GFMBench's
# own environment.
RUN pip install --no-cache-dir -r /opt/gfmbench-api/basic_requirements.txt \
    && pip install --no-cache-dir -r /opt/jepa-dna/requirements.txt

# Upstream's own PYTHONPATH instruction: both repo roots, neither installed.
ENV PYTHONPATH=/opt/jepa-dna:/opt/gfmbench-api
# Compute2 bind-mounts $HOME into the container, where a stale ~/.local
# otherwise shadows the image's own packages.
ENV PYTHONNOUSERSITE=1
# Default to a path that exists in the image so an unmounted run still works;
# on Compute2 bind-mount a Storage3 cache over it so nothing is refetched.
ENV HF_HOME=/opt/hf-cache
RUN mkdir -p /opt/hf-cache

COPY build_check.py /opt/build_check.py
RUN python /opt/build_check.py

WORKDIR /opt/jepa-dna

LABEL org.opencontainers.image.title="jepa-dna" \
      org.opencontainers.image.description="JEPA-DNA — genomic foundation model with a joint-embedding predictive objective over DNABERT-2 / HyenaDNA / NTv3 encoders; torch 2.6.0 + GFMBench-api v1.0.1; A100/H100" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.documentation="https://github.com/bradleylab/ml-containers/blob/main/jepa-dna/README.md" \
      org.opencontainers.image.version="v1" \
      org.opencontainers.image.vendor="bradleylab" \
      org.opencontainers.image.licenses="Apache-2.0 AND LicenseRef-NVIDIA-OneWay-Noncommercial" \
      bradleylab.model.upstream="https://github.com/NVIDIA-BioNeMo/JEPA-DNA" \
      bradleylab.model.task="DNA sequence representation learning + genomic benchmark evaluation" \
      bradleylab.model.sensor="nucleotide-sequence" \
      bradleylab.model.status="experimental" \
      bradleylab.model.licence.note="code Apache-2.0; WEIGHTS NVIDIA One-Way Noncommercial — non-commercial use only, so checkpoints are NOT baked into this image and are mounted at run time, and anything derived from them inherits the restriction. Each checkpoint is a target encoder that also needs its base encoder weights, whose licenses differ and whose Hub declarations contradict upstream's code comments: DNABERT-2 (zhihan1996/DNABERT-2-117M) declares NO license on the Hub although the code annotates it Apache-2.0; HyenaDNA (LongSafari/hyenadna-tiny-16k-seqlen-d128-hf) is BSD-3-Clause, also annotated Apache-2.0; NTv3 (InstaDeepAI/NTv3_*_pre) is non-commercial behind an auto-approved gate. Verified against the Hub API 2026-12-23." \
      bradleylab.model.weights.source="huggingface:nvidia/NV-JEPA-DNA-DNABERT2 | NV-JEPA-DNA-HyenaDNA | NV-JEPA-DNA-NTv3 (runtime mount; NVIDIA One-Way Noncommercial)" \
      bradleylab.build.jepa_dna_commit="${JEPA_DNA_COMMIT}" \
      bradleylab.build.gfmbench_tag="${GFMBENCH_TAG}"
