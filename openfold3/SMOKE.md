# OpenFold3 — smoke test on Compute2

First working prediction from this image on the cluster, 2026-12-24.

## What ran

Job `5236568` on `c2-gpu-016` (H100 80GB HBM3, driver 580.105.08). In the
container: `openfold3 0.5.1 | torch 2.10.0 | cuda 12.9`, `cuda available: True`.

Input was human ubiquitin (PDB 1UBQ), 76 residues, one chain, with a
**single-sequence MSA** — an alignment file containing the query and nothing
else — and no templates. One diffusion sample, seed 42.

| | |
|---|---|
| Wall time | 70 s, of which 16.7 s was the prediction step |
| Peak GPU memory | 2,207 MiB (sampled from `nvidia-smi` every 2 s) |
| Queries | 1 successful, 0 failed |
| Output | `1ubq_seed_42_sample_1_model.cif`, 63,683 bytes, plus per-sample and aggregated confidences |
| avg_plddt | 84.62 |
| ptm | 0.8360 |
| iptm | 0.0000 (single chain — no interface exists to score) |
| has_clash | 0 |

This establishes that the image runs on an H100, loads the staged parameters
with no network access, and writes a complete structure. **It does not
establish prediction quality.** A single-sequence input skips the MSA features
the model depends on, and ubiquitin is among the most represented folds in any
training set. Treat the memory and runtime figures as a floor: a real target
with a deep MSA uses substantially more of both.

## Two things the job must set

**The NVIDIA environment has to be in the image, not on `--export`.** Enroot's
nvidia hook keys on `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES`,
and it runs before the container exists, so passing them through
`srun --export` does nothing. Without them `torch` imports cleanly and then
reports `cuda available: False`, with `libcuda.so.1` — the driver library the
hook injects — absent (job 5228799). They are now set in the Dockerfile. Images
built on an `nvidia/cuda` or `pytorch` base inherit them; the ones here on a
plain base set them by hand, as 17 of this repository's Dockerfiles do. This
image is on a plain `ubuntu` base with pixi supplying the CUDA toolkit from
conda-forge, so the toolkit is present while the driver interface is not.

**`TRITON_CACHE_DIR` must point somewhere writable.** Triton compiles kernels
on first use and caches them inside the pixi environment, which is read-only in
the squashfs. Without it the run reaches the diffusion step and then fails the
query with `[Errno 30] Read-only file system` under
`.pixi/envs/openfold3-cuda12/caches/triton` (job 5236318). The same applies to
`TORCHINDUCTOR_CACHE_DIR` and `XDG_CACHE_HOME`.

## Invocation

```bash
srun --container-image=/storage3/fs1/.../bradleylab+openfold3+v1.sqsh \
     --container-mounts="$PARAMS:/params:ro,$JOB:$JOB" \
     --container-workdir="$JOB" \
     bash -lc '
       source /opt/activate.sh
       export TRITON_CACHE_DIR=$JOB/triton-cache
       export TORCHINDUCTOR_CACHE_DIR=$JOB/inductor-cache
       export XDG_CACHE_HOME=$JOB/xdg-cache
       export PYTHONNOUSERSITE=1
       mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $XDG_CACHE_HOME
       run_openfold predict \
         --query-json $JOB/query.json \
         --use-msa-server=False \
         --inference-ckpt-path /params/of3-ob-2025-06-30-174k.pt \
         --output-dir $JOB/out \
         --num-diffusion-samples 1
     '
```

`source /opt/activate.sh` is belt and braces — the image also writes the
activation into `/etc/profile.d`, so a `bash -lc` invocation picks it up — but
it makes the dependency explicit for anyone copying this.

## Artifacts

| | |
|---|---|
| Image index | `sha256:6615fe27510654739a2ce0539735862b254f994007957ca50f1319b4a6d3643e` |
| amd64 manifest | `sha256:605a814c8672d37027c87bb8f93a99828eeabac671f0b86bd9bf31787c008122` |
| squashfs | `Active/c2_jobs/bradleylab+openfold3+v1.sqsh`, 14,069,604,352 B, `sha256:4a03e1951d119eb3fd13eaddb5c06dc0c1658492d98d85f17e8d0ffa68b12ec9` |
| Parameters | `Active/bio-models/models/openfold3/v0.5.1/of3-ob-2025-06-30-174k.pt`, 2,287,872,989 B, `sha256:bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4` |
