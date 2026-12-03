# syntax=docker/dockerfile:1
# cellgemma — CellGemma, Google DeepMind's model of single-cell transcriptional
# responses to perturbations.
#
# CellGemma is Gemma 4 E4B (8 B parameters with embeddings, 4.5 B effective)
# with a 20 K-symbol gene vocabulary, fine-tuned on ten public perturbation
# datasets: small molecules, single and combinatorial CRISPR screens, cytokines
# and clinical cohorts. Given a control cell's top 1,000 genes and a
# perturbation, it writes a ranked list of genes that move up or down relative to
# the dataset's mean shift; a small dataset-specific ExpressionDecoder turns that
# list into predicted expression and log-fold change. This image holds the
# model card's inference code as a Python module and one command,
# cellgemma-predict.
#
# Weights:     https://huggingface.co/google/cellgemma-e4b @ 6212145 (Apache-2.0,
#              not gated); NOT baked. cellgemma-fetch-weights puts them in
#              $HF_HOME once (15.5 GB), and every run reads that cache.
# Code:        the model card's "Getting Started" Python; Google published no
#              separate code repository.
# Report:      https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf
#
# transformers 5.25.0 is the release current when CellGemma came out; it carries
# the Gemma 4 text model with the per-layer head sizes and proportional RoPE
# that CellGemma's config uses. Nothing is compiled, so the runtime base is
# enough.
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONPATH=/opt/cellgemma/lib

# This base's Python 3.12 lives in /usr/local and carries an EXTERNALLY-MANAGED
# marker, so pip refuses to install into it (PEP 668). A container has no other
# environment worth protecting, and the esm image takes the same override.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# The base ships spin, a scientific-python development task runner, capped at
# click<8.4; huggingface-hub 2.5.0 needs click>=8.4.2, so no click version
# satisfies both. Nothing here runs spin, so it goes, and the pip check below
# would name it if anything in the image actually depended on it.
RUN pip uninstall --yes spin

# --no-deps: the lock file lists every package, so pip cannot replace the base
# image's torch. pip check then proves the set is complete and consistent.
COPY requirements.lock.txt /opt/cellgemma/requirements.lock.txt
RUN pip install --no-deps -r /opt/cellgemma/requirements.lock.txt && pip check

COPY scripts/cellgemma_lib.py /opt/cellgemma/lib/
COPY scripts/cellgemma-predict scripts/cellgemma-fetch-weights scripts/cellgemma-selftest /usr/local/bin/
RUN chmod 755 /usr/local/bin/cellgemma-*

# Runs read the weight cache only, so a missing or partial cache fails at load
# instead of starting a 15.5 GB download inside a job. Set HF_HOME inside the
# container command to the shared cache; cellgemma-fetch-weights turns offline
# mode off for itself.
ENV HF_HOME=/root/.cache/huggingface \
    HF_HUB_OFFLINE=1

# transformers 5.25 kernelizes by default (use_kernels defaults to True) and
# downloads a fused activation kernel from the Hub at from_pretrained time, which
# offline mode then refuses. USE_HUB_KERNELS is transformers' own switch for
# this, so the model runs its reference PyTorch path and the image needs no
# network at run time. Setting it here rather than passing use_kernels=False
# keeps load_model a verbatim copy of the model card's code and covers any other
# entry point into the image.
ENV USE_HUB_KERNELS=NO

# Prompt builder, output parser and decoder on a synthetic cell; CPU, no weights,
# network disabled.
RUN --network=none NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES="" cellgemma-selftest

WORKDIR /work

LABEL org.opencontainers.image.title="cellgemma" \
      org.opencontainers.image.description="CellGemma (Google DeepMind, Gemma 4 E4B): predicts single-cell transcriptional responses to drugs, gene knockdowns, cytokines and clinical treatments as ranked up/down genes, decoded to expression and log-fold change" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.documentation="https://github.com/bradleylab/ml-containers/blob/main/cellgemma/README.md" \
      org.opencontainers.image.version="v1" \
      org.opencontainers.image.vendor="bradleylab" \
      org.opencontainers.image.licenses="Apache-2.0" \
      bradleylab.model.upstream="https://huggingface.co/google/cellgemma-e4b" \
      bradleylab.model.paper="https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf" \
      bradleylab.model.task="single-cell perturbation response prediction: ranked residual differentially expressed genes, decoded to expression and log-fold change" \
      bradleylab.model.sensor="single-cell RNA-seq" \
      bradleylab.model.status="experimental" \
      bradleylab.model.domain="biology" \
      bradleylab.model.gpu="sm_90" \
      bradleylab.model.weights.source="huggingface:google/cellgemma-e4b @ 6212145 (runtime cache; Apache-2.0, not gated)" \
      bradleylab.model.weights.license="Apache-2.0"

CMD ["bash"]
