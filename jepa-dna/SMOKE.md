# JEPA-DNA — smoke test on Compute2

First run of this image on the cluster, 2026-12-24.

## What ran

Job `5236569` on `c2-gpu-008` (H100 80GB HBM3, driver 580.105.08). In the
container: `torch 2.6.0+cu124 | cuda 12.4`, `cuda available: True`.

The DNABERT-2 variant: the staged target encoder
(`nvidia/NV-JEPA-DNA-DNABERT2`) loaded over a DNABERT-2 backbone read from the
staged encoder directory, then one forward pass.

| | |
|---|---|
| Wall time | 14 s for the whole job; 0.19 s for the forward pass |
| Encoder construction | 1.1 s, from the staged directory, no network |
| Checkpoint load | `missing=0 unexpected=0` |
| Input | one fixed synthetic sequence, 384 nt → 98 BPE tokens |
| Token embeddings | `(1, 98, 768)`, float32 |
| Pooled representation | `(1, 768)`, L2 norm 9.4899 |
| Peak GPU | 498.2 MiB |

The memory figure is `torch.cuda.max_memory_allocated()` — what the allocator
handed out, not total process GPU usage, which is higher once the CUDA context
and cuDNN workspaces are counted. For one short sequence the honest statement
is that this model is small and nothing here approaches the card's capacity.

The input is a fixed synthetic ACGT string rather than a genomic fragment, so
the result carries no dataset-provenance question. This validates the
installation — real weights, real GPU, a finite embedding of the right shape —
and says nothing about representation quality.

## What the second return value is

`model(input_ids, attention_mask)` returns a pair. The second element is
`(1, 98, 4096)`: per-token logits over DNABERT-2's 4096-entry BPE vocabulary,
**not** a pooled vector. The sequence representation the model card describes
comes from `embeddings_to_representative(embeddings, attention_mask)`, which is
what produced the `(1, 768)` above. Worth stating because the shapes make the
mistake easy.

## Offline loading

`DNABERT2Model` takes `model_name` as a constructor argument and passes it
straight to `from_pretrained`, which accepts a directory, so the staged copy is
used directly and `HF_HUB_OFFLINE=1` holds for the whole run. No Hub-cache
layout is needed for this model.

Set `PYTHONNOUSERSITE=1`: `$HOME` is bind-mounted into the container, and
without it a user-site package can shadow one of the image's pinned versions.

## Invocation

```bash
srun --container-image=/storage3/fs1/.../bradleylab+jepa-dna+v1.sqsh \
     --container-mounts="$WEIGHTS:/weights:ro,$WORK:/outdir" \
     --container-workdir=/outdir \
     bash -lc '
       export HF_HOME=/outdir/hf-cache
       export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
       export PYTHONNOUSERSITE=1
       python /outdir/your_script.py
     '
```

DNABERT-2 ships custom modeling code that `trust_remote_code=True` executes;
the staged copy includes those files, so this works with no network. The
modules are written under `HF_HOME`, which therefore has to be writable.

## Artifacts

| | |
|---|---|
| Image index | `sha256:e4438c5bcf2a7ba119b25b02ab780788ad9e27b23b2dd3ee3521c3a15eb57188` |
| amd64 manifest | `sha256:d96dc0a35ebbf5bb990e13dfc6369e003dea6518790171dd4d57d0d9e27e9d9d` |
| squashfs | `Active/c2_jobs/bradleylab+jepa-dna+v1.sqsh`, 6,818,430,976 B, `sha256:631cf4ccb25b09d507dc9d434b3e67abb5df05001cd5cd8b26ce3cd972ffa487` |

Weights are staged under `Active/bio-models/models/jepa-dna/v1/`, each
directory carrying `MANIFEST.sha256` and a `PROVENANCE.txt` naming the Hub
repository and the exact revision:

| Path | Repository | Revision |
|---|---|---|
| `targets/dnabert2` | `nvidia/NV-JEPA-DNA-DNABERT2` | `77aafcf92a35a6fdfcf598f33733cd02ae737888` |
| `targets/hyenadna` | `nvidia/NV-JEPA-DNA-HyenaDNA` | `d519028d5bdfe6a1d8bb130638b49a1d7ec4bdd4` |
| `targets/ntv3` | `nvidia/NV-JEPA-DNA-NTv3` | `be526df5438b375223017051b1a36d8b9dee2f59` |
| `encoders/dnabert2` | `zhihan1996/DNABERT-2-117M` | `7bce263b15377fc15361f52cfab88f8b586abda0` |
| `encoders/hyenadna` | `LongSafari/hyenadna-tiny-16k-seqlen-d128-hf` | `d79fa37e2cd62dd338103c630f95be8f90812d46` |

All three target encoders are NVIDIA One-Way Non-Commercial, so anything
derived from them inherits that restriction. The NTv3 target is staged but its
**base** encoder is not: `InstaDeepAI/NTv3_*_pre` sits behind a gate, so the
NTv3 variant cannot be run from these files alone. The DNABERT-2 and HyenaDNA
pairs are both complete.

Only the DNABERT-2 variant has been exercised here.
