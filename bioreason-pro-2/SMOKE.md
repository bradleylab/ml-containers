# BioReason-Pro-2 — smoke test on Compute2

First working prediction from this image on the cluster, 2026-12-25.

## What ran

Job `5237484` on `c2-gpu-011` (H100 80GB HBM3, driver 580.105.08). In the
container: `torch 2.13.0+cu130 | cuda 13.0 | vllm 0.27.1`.

One protein — `O60667`, human, 390 residues — taken from upstream's own
`data/examples/proteins.tsv`. Sequence-only: the input carries no
`structure_path` column, and `--interpro` was off.

| | |
|---|---|
| Wall time | 211 s end to end (engine start, GO-GPT, generation) |
| Peak GPU memory | 76,759 MiB, with `--gpu_memory_utilization 0.85` |
| Output | `pred.tsv`, 17,145 B, plus `pred_gogpt.json`, 4,301 B |
| GO-GPT terms | 4,282 characters of predicted GO terms |
| Generated reasoning | 7,927 characters |
| InterPro features | `None annotated` — expected with `--interpro` off |

The model produced a substantive reasoning trace: it identifies a cleavable
signal peptide in the first sixteen residues, places the mature protein from
residue 17, and assigns an extracellular region, a single transmembrane helix
and a cytoplasmic tail, before giving GO terms.

**That reasoning was not checked against the protein's actual annotations.**
This records that the installation produces well-formed output, not that the
output is right. And because the run is sequence-only, its numbers are not
comparable to the published CAFA benchmark, which runs through `eval.py` with
`--use_structure` defaulting to `True`.

The peak figure is near the 85% of 80 GB the run was told it could take, so it
reflects the cap, not a measured requirement. Upstream records that inference
fits one 80 GB card; a smaller `--gpu_memory_utilization` will fit a smaller
budget.

## Three things the job must do

**gcc has to be in the image.** vllm's Triton backend compiles a CUDA utility
module on the first kernel launch, and the `nvidia/cuda` "runtime" base ships
no compiler, so inference died 29 s in with "Failed to find C compiler". Fixed
in the Dockerfile.

**Cache directories must point off `$HOME`.** `$HOME` is bind-mounted into the
container from a home filesystem that is currently 100% full, so Triton's
default `$HOME/.triton/cache` fails with `[Errno 28] No space left on device`.
Set `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `XDG_CACHE_HOME` and
`VLLM_CACHE_ROOT` at writable paths.

**The GO embeddings archive must be extracted.** The dataset ships one
`go_embeddings.tar.gz`; without extracting it the run gets all the way through
GO-GPT and then fails with `No .safetensors files found in directory`. The
archive carries its own `go_embeddings/` top-level directory, so it is
extracted with `--strip-components=1` to leave 43,248 `.safetensors` files flat
in the staged directory.

## Offline loading

`--checkpoint` and `--go_embeddings_path` take directories, but ESM3 and GO-GPT
load by Hub id. Both are therefore staged into a Hub-cache layout at
`hf-cache/hub/`, with **relative** symlinks into the staged copies — an
absolute `/storage3/...` target would dangle inside the container, where only
the mount point exists. With that in place `HF_HUB_OFFLINE=1` holds for the
whole run.

Note that GO-GPT's `config.json` names a third model, `facebook/esm2_t33_650M_UR50D`
(MIT), as its frozen protein encoder. It is not mentioned in upstream's asset
downloader and has to be staged separately.

## Invocation

```bash
srun --container-image=/storage3/fs1/.../bradleylab+bioreason-pro-2+v1.sqsh \
     --container-mounts="$W:/weights:ro,$WORK:$WORK" \
     --container-workdir=/opt/bioreason \
     bash -lc '
       export PYTHONNOUSERSITE=1
       export HF_HOME=/weights/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
       export TRITON_CACHE_DIR=$WORK/triton-cache
       export TORCHINDUCTOR_CACHE_DIR=$WORK/inductor-cache
       export XDG_CACHE_HOME=$WORK/xdg-cache
       export VLLM_CACHE_ROOT=$WORK/vllm-cache
       export BRP_ASSETS_DIR=$WORK/assets
       mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $XDG_CACHE_HOME $VLLM_CACHE_ROOT $BRP_ASSETS_DIR
       python predict.py \
         --input $WORK/one.tsv --output $WORK/out/pred.tsv \
         --model rl --checkpoint /weights/bioreason \
         --go_embeddings_path /weights/go-embeddings \
         --batch_size 1 --gpu_memory_utilization 0.85
     '
```

## Artifacts

| | |
|---|---|
| Image index | `sha256:aa7fb1245e42b05a933ee48d57170e11fc1a6757d06dee09fcbd0622393a9b0d` |
| amd64 manifest | `sha256:017e5e2ed019fbe4161bb2fe0d09edcbecfc9029f7446b41195000405752d964` |
| squashfs | `Active/c2_jobs/bradleylab+bioreason-pro-2+v1.sqsh`, 13,503,000,576 B, `sha256:56c09cbd2662a91e49d6b692306569514bf0f6f756cfc9b0de1965fe277fcb8e` |

Assets staged under `Active/bio-models/models/bioreason-pro-2/9b-rl/`, each
directory carrying `MANIFEST.sha256` and a `PROVENANCE.txt` naming the Hub
repository and revision:

| Path | Repository | Revision | License |
|---|---|---|---|
| `bioreason` | `nvidia/BioReason-Pro-2-9B-RL` | `8ad63e31433f36b80d0f85cf4f03e62f3ee724eb` | OpenMDW-1.1 |
| `gogpt/ep75` | `wanglab/gogpt-v2` (branch `ep75`) | `ca9e5cf53abddc66a7d8e1354dba6449d1cc4f9f` | MIT |
| `esm3` | `biohub/esm3-sm-open-v1` | `8a058b3477b2e03f5871cad06a8ead1c66077441` | none declared on the Hub |
| `esm2-650m` | `facebook/esm2_t33_650M_UR50D` | `08e4846e537177426273712802403f7ba8261b6c` | MIT |
| `go-embeddings` | `wanglab/bioreason-pro-go-embeddings` | `c7319f0230214f82b607b92c480c9bcee69aef90` | Apache-2.0 |

`bioreason2/paths.py` pins GO-GPT to revision `ep75`, which is a different
commit from `main`. Here that distinction has no effect: every file is
byte-identical across the two branches, `model.safetensors` included. It is
recorded because the code names a specific revision and a future one may
diverge.
