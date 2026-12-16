# segment-any-tree-v2 — smoke test

## 1. Build (GitHub Actions)

The build ends with a check run on the CPU with `--network=none`. It imports
`flash_attn`, `pointops`, `torch_cluster`, `torch_scatter`, `spconv.pytorch`,
`laspy` and `lazrs`, prints each version, and constructs the model from
upstream's `configs/segmentanytreev2_forinstance_v3.py` with flash attention
enabled.

Upstream's loss allocates its class-weight tensor with `.cuda()` at construction
time, which a CPU runner cannot do. The check rewrites that one call, constructs
the model, then restores upstream's bytes and asserts the file is byte-identical
again — so the image ships upstream's code and inference takes the original CUDA
path.

**A CPU build cannot test a forward pass.** `segmentanytreev2.predict` exits
immediately without a CUDA device, by upstream's own design, so construction is
as far as the build gets. Everything below exists because of that.

## 2. Compute2, H100

### Weights

The image does not carry the checkpoint: the Dockerfile removes upstream's
`weights/` directory, so `--weights` is required and the default path is empty.
Upstream keeps both checkpoints in the repository under Git LFS, and Compute2 has
no `git-lfs`, so fetch the object directly — verified reachable from the login
node:

```bash
JOB=/storage3/fs1/alexander.s.bradley/Active/<job dir>
curl -L -o $JOB/model.pth \
  https://media.githubusercontent.com/media/SmartForest-no/SegmentAnyTreeV2/40f82a84b61d8b921ef19eecc0dbeec4bb49daa2/weights/segmentanytreev2_forinstance_v3.pth
sha256sum -c <<<'045e1ee817257f04592ee6857da6d1860ff9bb5e640b8b8f91c3184f2b1e7fb0  '$JOB/model.pth
```

413,074,114 bytes. A plain `git clone` or a `raw.githubusercontent.com` fetch
returns a 134-byte LFS pointer instead, which upstream's troubleshooting table
also warns about; the hash check above is what catches it.

### Import

A CPU job, because `enroot import` needs no GPU and the GPU partition is the
scarce one. Unpack on node-local `/tmp` — `TMPDIR` on a shared filesystem makes
the import crawl — and use the anonymous registry config, since the saved GHCR
credential returns 403.

```bash
srun -A compute2-alexander.s.bradley \
  -p general-cpu \
  --cpus-per-task=8 \
  --mem=48G \
  bash -c '
    base=/scratch2/fs1/alexander.s.bradley
    export ENROOT_CACHE_PATH=$base/enroot-cache ENROOT_RUNTIME_PATH=$base/enroot-runtime
    export ENROOT_CONFIG_PATH=$base/enroot_anon_config TMPDIR=/tmp
    enroot import -o satv2-<sha>.sqsh docker://ghcr.io#bradleylab/segment-any-tree-v2:<sha>'
```

Import to a `.part` path and `mv` it into place, so an interrupted import cannot
leave a truncated `.sqsh` that a later job silently reuses.

### Run

```bash
srun -A compute2-alexander.s.bradley \
  -p general-gpu \
  --gpus=1 \
  --cpus-per-task=8 \
  --mem=192G \
  --container-image=$JOB/satv2-<sha>.sqsh \
  --container-mounts=$JOB:/inputs:ro,$JOB/out:/results \
  --container-workdir=/opt/satv2 \
  bash -euc '
    export PYTHONNOUSERSITE=1 PYTHONPATH=/opt/satv2
    python -u -m segmentanytreev2.predict /inputs/plot.laz --weights /inputs/model.pth --out /results'
```

`PYTHONNOUSERSITE=1` matters because `$HOME` is mounted into the container and
`~/.local` packages would otherwise shadow the image's. Request host memory
generously: GPU memory does not grow with plot size, but host memory does —
upstream puts a 40-million-point plot at 120 GB.

The job log will contain `/etc/bash.bashrc: line 7: PS1: unbound variable`. That
is `set -u` meeting the image's interactive bashrc; it is noise, not a failure.

What to check:

- The run prints one line per file giving points, voxels, windows, trees and
  seconds, then names the two outputs it wrote.
- Throughput should land near upstream's figure of about 37.5 s per million
  points on one A100, scaled for the H100 — but voxel count drives the time, not
  point count, so a dense plot of few voxels runs much faster per point.
- `smoke/check_satv2_output.py` re-reads both files and fails on any altered,
  missing or reordered source record, an instance identifier that is not a
  non-negative integer, a semantic class outside `{0, 1, 2}`, or a tree table
  whose per-tree point counts disagree with the segmented file. It prints
  `Verified N points, K proposals, M assigned`.

## 3. Recorded run

Image tag `3ba906c0f0e881a0fe84601cb543789501ab25ef`, digest
`sha256:7fe58018f1db3f1f57c238df82868f16cc40050e6b2bf10b45e54194b7b313b0`,
imported to a 14,320,123,904-byte squashfs
(`c6c92cd60737cf6d443da7415056bc9b435823a2b57fd72d75f274583735591f`) in 3m26s on
`c2-node-009`. The FOR-instance v3 checkpoint, hash as above. Two plots, single
pass, no test-time augmentation, both on one H100 80GB HBM3 (`c2-gpu-005`).

| plot | points | voxels | windows | trees | GPU time | s per Mpt | assigned |
|---|---|---|---|---|---|---|---|
| Tyson `TRC_BP7_20250902` | 58,155,074 | 2.40 M | 4,368 | 1,056 | 502 s | 8.6 | 35,788,452 |
| Madagascar `2025-10-29_01-33-07` | 34,560,708 | 7.68 M | 8,940 | 2,663 | 1,319 s | 38.2 | 23,552,994 |

Both passed the output check with no altered source records. Wall times were
10m12s and 23m04s.

Madagascar's 38.2 s per million points sits almost exactly on upstream's 37.5 s
per million for an A100, which is the closest thing here to independent evidence
that the image's inference path is the one upstream measured. Tyson's 8.6 s is
not an H100 speedup: that plot voxelizes to 2.40 M voxels against Madagascar's
7.68 M, and the model's work scales with voxels.

Stem densities are plausible for closed forest — tree tops span 251 × 224 m at
Tyson for 188 trees per hectare, and 386 × 320 m in Madagascar for 216.

**One Tyson instance does not survive arithmetic, and should be looked at before
these proposals are used.** Instance 451 holds 10,602,418 points, 30% of every
point the model assigned and 18% of the whole scan, against a median of 1,078
points per tree; it is logged as a single 20.6 m tree with score 0.817. At that
plot's mean density of about 1,030 points per square meter, 10.6 M points covers
roughly a hectare of ground, which no single tree does. The six largest
instances all have their tops inside one patch about 20 m by 16 m and together
hold 52% of the assigned points. A merged canopy mass is the obvious reading,
but no one has opened the cloud to confirm it, so treat it as unexplained rather
than diagnosed. The remaining 1,050 instances are unaffected by whatever this is.

Thirty-six Tyson instances and 61 Madagascar instances are under 2 m tall, which
the upstream model does not claim to exclude.
