# jepa-dna — genomic foundation model with a joint-embedding predictive objective

NVIDIA's JEPA-DNA trains a target encoder on top of an existing DNA encoder with
a joint-embedding predictive objective alongside generative pretraining, so the
learned representation carries global functional structure rather than local
nucleotide statistics alone. Three encoders have released checkpoints: DNABERT-2,
HyenaDNA and Nucleotide Transformer v3.

- Upstream: https://github.com/NVIDIA-BioNeMo/JEPA-DNA (no tags; commit `99e4433`, 2026-07-21)
- Benchmark library: https://github.com/NVIDIA/GFMBench-api (tag `v1.0.1`, 2026-10-11)
- Checkpoints: https://huggingface.co/collections/nvidia/jepa-dna
- Paper: "JEPA-DNA: Grounding genomic foundation models through joint-embedding
  predictive architectures"

## License — read this before using an output

**The code is Apache-2.0. The weights are not.** Every released checkpoint is
under the [NVIDIA One-Way Non-Commercial License](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf).
Academic research use is permitted; commercial use is not. Two consequences:

- **No checkpoint is baked into this image.** It is published to a public
  registry, and a non-commercially-licensed checkpoint must not ride along in
  one. Weights are staged on Storage3 and bind-mounted at run time.
- **Anything derived from a JEPA-DNA checkpoint inherits that restriction.**
  Embeddings, benchmark numbers and fine-tuned weights all do.

The `nvidia/NV-JEPA-DNA-*` checkpoints are ungated and download without a token.

## Encoder variants, and which are usable here

Each checkpoint is a *target encoder* for a base model, so running one needs the
base encoder's own weights as well.

| Variant | Base encoder weights | License, as the Hub itself declares it | Access |
|---------|----------------------|----------------------------------------|--------|
| DNABERT-2 | `zhihan1996/DNABERT-2-117M` | **none declared** | ungated |
| HyenaDNA | `LongSafari/hyenadna-tiny-16k-seqlen-d128-hf` | BSD-3-Clause | ungated |
| NTv3 | `InstaDeepAI/NTv3_8M_pre`, `NTv3_100M_pre` | "other" — non-commercial | gated, auto-approved |

**Upstream's own license comments disagree with the Hub on two of the three.**
`jepa_dna/models/encoders/` annotates DNABERT-2 and HyenaDNA as Apache-2.0; the
Hub says DNABERT-2 declares no license at all and HyenaDNA is BSD-3-Clause.
Verified against the Hub API on 2026-12-23. Where the two disagree, the Hub's
own declaration is the one recorded here — do not propagate the code comment.

DNABERT-2 and HyenaDNA are the two variants usable without an access grant.
NTv3's gate is auto-approved, so it needs a Hugging Face token whose account has
accepted the terms, not a human review.

DNABERT-2's Hugging Face repository is loaded with `trust_remote_code=True`,
which executes code fetched from the Hub — so its repository must be cached
deliberately rather than pulled inside a job.

## Image tag

`ghcr.io/bradleylab/jepa-dna:latest` (also `:v1`, `:torch2.6-cu124`)

## Contents

- `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` — torch 2.6.0, CUDA 12.4,
  Python 3.11. Covers A100 (sm_80) and H100 (sm_90).
- Upstream's fully pinned `requirements.txt` (numpy 2.3.4, transformers 4.57.1,
  tokenizers 0.22.2) plus GFMBench-api's `basic_requirements.txt`.
- Both repository trees on `PYTHONPATH=/opt/jepa-dna:/opt/gfmbench-api`, neither
  installed as a package — which is upstream's own instruction, since
  GFMBench-api is explicitly "not installed as a pip package".
- `PYTHONNOUSERSITE=1`, because Compute2 bind-mounts `$HOME` and a stale
  `~/.local` would otherwise shadow the image's packages.

### Two upstream instructions that contradict each other

Upstream's README says to create the environment with `python=3.10`, while the
same repository's `requirements.txt` pins `numpy==2.3.4`, which requires Python
3.11 or newer. Both cannot hold. This image follows the pin and the build check
asserts `>=3.11`, so the conflict cannot resolve quietly to an older numpy.

### The two requirement sets conflict on numpy

JEPA-DNA pins `numpy==2.3.4`. GFMBench-api v1.0.1 pins `numpy==1.26.4`. Both
are exact, so they cannot both hold, and installing the two files in sequence
leaves whichever ran last — silently. The first build of this image came out
with numpy 1.26.4 purely because GFMBench's file was installed second; the
build check caught it and failed the build.

This image installs GFMBench's requirements first and JEPA-DNA's second, so the
model the image exists to run keeps its own pin, and the build check asserts
numpy 2.3.4 so the choice cannot revert to an ordering accident. The same
ordering also leaves JEPA-DNA's `biopython` 1.86 and `pyfaidx` 0.9.0.3 in place
rather than GFMBench's slightly newer pins.

**What this costs:** a GFMBench benchmark run inside this image executes against
numpy 2.3.4, not the 1.26.4 the harness pins. Numbers produced here are
therefore not a faithful reproduction of GFMBench's own environment, and should
not be reported as matching published GFMBench results without checking that
the difference does not matter for the metric in question. Nothing in either
repository states which numpy is intended; if GFMBench fidelity turns out to
matter more than the model's pin, reverse the two install lines and flip the
build-check assertion.

`flash-attn` is omitted. Upstream marks it "(Optional, for DNABERT-2 with flash
attention)", and building it from source costs more CI time than the attention
path saves; DNABERT-2 runs without it.

## Running on Compute2

The verified invocation, with its job id, measured GPU memory and runtime, is in
[SMOKE.md](SMOKE.md).
