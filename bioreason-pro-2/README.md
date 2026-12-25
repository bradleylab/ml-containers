# bioreason-pro-2 — protein function prediction with multimodal reasoning

BioReason-Pro-2 is a 9B reasoning model that predicts protein function and
writes out its reasoning: a summary, InterPro entries, and confident versus
speculated GO terms. It reads a protein sequence, and optionally a structure and
interaction partners, combining a Qwen3.5-9B language backbone with ESM3
protein embeddings and GO-GPT's GO-term predictions.

- Upstream: https://github.com/NVIDIA-BioNeMo/BioReason-Pro-2 (no tags; commit `49ce209`, 2026-12-07)
- Weights: [`nvidia/BioReason-Pro-2-9B-RL`](https://huggingface.co/nvidia/BioReason-Pro-2-9B-RL) (default) and `-9B-SFT`

## Licensing

| Component | License | Access |
|---|---|---|
| Code | MIT | — |
| Weights (`-9B-RL`, `-9B-SFT`) | OpenMDW-1.1 | ungated |
| GO-GPT (`wanglab/gogpt-v2`) | MIT | ungated |
| GO embeddings dataset | Apache-2.0 | ungated |
| ESM3 (`biohub/esm3-sm-open-v1`) | **none declared on the Hub** | ungated |
| Qwen3.5-9B backbone | Apache-2.0 | ungated |

OpenMDW-1.1 grants use of the model materials without restriction, subject to a
patent-retaliation termination clause, and leaves clearing third-party rights to
the user. Nothing here is gated, and no weights are baked into the image — they
are staged on Storage3 and mounted.

The one gap worth knowing: the `esm` package on PyPI is MIT (Chan Zuckerberg
Biohub), but the ESM3 **weights** repository that package downloads declares no
license at all on the Hub. Verified against the Hub API on 2026-12-23. Treat
anything derived from those weights as having undetermined terms until that is
resolved.

## Image tag

`ghcr.io/bradleylab/bioreason-pro-2:latest` (also `:v1`)

## Contents, and what is deliberately absent

Built on `nvidia/cuda:12.9.2-runtime-ubuntu24.04`, whose system Python is 3.12 —
the floor upstream's `pyproject.toml` declares. Packages live in a venv at
`/opt/venv` rather than overriding Ubuntu 24.04's externally-managed system
interpreter.

This image carries **only upstream's inference environment**. Upstream ships two
that pin different `torch` and `transformers` versions and cannot coexist in one
interpreter:

| | inference (built here) | training (not built) |
|---|---|---|
| torch | 2.13.0, via `vllm==0.27.1` | 2.7.1 |
| transformers | 5.15.1 | 5.5.0 |
| flash-attn | not needed | 2.8.3, built against `nvcc` |

So there is no flash-attn here and no training stack. That is the inference
environment upstream specifies, not a reduction of it — `predict.py` and
`eval.py` import flash-attn nowhere, and it appears only in upstream's training
recipe.

`esm==3.4.0` installs with `--no-deps`, which is upstream's own instruction: it
pins torch 2.11 and transformers<5, neither of which the inference stack meets.
The dependencies that stripping actually removes are re-declared in upstream's
`pyproject.toml`, so the `[eval]` install supplies them.

## Hardware

Upstream records that inference fits one 80 GB card, which an H100 on
`general-gpu` satisfies. vLLM takes 0.45 of the GPU by default
(`--gpu_memory_utilization`); ESM3 and the GO encoder allocate outside that
share, so the three together are what the budget has to cover.

## Assets, and the one that is not staged

`scripts/data/download_assets.py` fetches what the repository does not ship:

- **GO embeddings** — required for everything. Staged.
- **CAFA 6 IA weights** — scoring only. Not staged (`--skip-ia`).
- **AlphaFold structures** — ~150 GB, or ~108 GB for the subset the corpus
  references. **Not staged** (`--skip-structures`).

Without the structures the model sees the sequence alone. No flag is needed for
that in `predict.py`: a structure is an optional per-row `structure_path` column
in the input TSV (a PDB or mmCIF file, read by ESM3), so leaving the column out
is the sequence-only path. Upstream describes it as in distribution — the models
were trained with the structure withheld on half of all samples.

**A sequence-only run is still not comparable to the published CAFA benchmark.**
That benchmark runs through `eval.py`, whose `--use_structure` defaults to
`True`, so the published figures were produced with the structures. Do not
report numbers from this image against them.

## InterPro is off, and should stay off here

`--interpro` submits sequences InterPro has not already scanned to EBI's
InterProScan service and requires a real contact email. That sends query
sequences to a third party, so it is not used from this image. A local
InterProScan 5.78-109.0 is the alternative; note that the online service runs
InterPro's current release, so only that exact local version matches the release
the models were trained on.

## Running on Compute2

The verified invocation, with its job id, measured GPU memory and runtime, is in
[SMOKE.md](SMOKE.md).
