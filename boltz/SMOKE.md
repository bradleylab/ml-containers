# boltz — smoke test

Verified on Compute2, 2026-12-24, job `5217863` on `c2-gpu-005`
(NVIDIA H100 80GB HBM3, driver 580.105.08).

Image `ghcr.io/bradleylab/boltz:v1`
(`sha256:a5a26867d21ac4027850b563040fe42a2b96ecdfd8659b0359d962036c5ac750`),
imported as `bradleylab+boltz+v1.sqsh`. Reported in-container:
`boltz 2.2.1 | torch 2.8.0+cu129 | cuda 12.9`.

## Result

| | |
|---|---|
| Input | human ubiquitin (PDB 1UBQ), 76 residues, single chain |
| MSA | `msa: empty` — single sequence, no database search |
| Diffusion samples | 1 |
| Wall time | 54 s, of which 8 s was the prediction step |
| Peak GPU memory | 3,207 MiB |
| Failed examples | 0 |
| Outputs | `ubiquitin_model_0.cif` plus confidence, PAE, PDE and pLDDT files |
| confidence_score | 0.9283 |
| complex_plddt | 0.9330 |
| ptm | 0.9092 |

`iptm` is 0.0, as expected for a monomer.

**What this does and does not establish.** It establishes that the image runs on
an H100, loads the staged weights with no network access, and writes a complete
prediction. It does not establish prediction quality: a single-sequence input
skips the MSA features the model relies on, and ubiquitin is among the most
represented folds in any training set, so a high score here is not evidence of
general accuracy. The memory and runtime figures are a floor — a real complex
with a deep MSA uses substantially more.

## Two things the image needs at run time

Neither is optional, and the image does not work without them.

**`NUMBA_CACHE_DIR` must point at a writable path.** Boltz decorates its MSA
featurizer `@numba.njit(cache=True)`, and numba writes that cache next to the
module — impossible inside a read-only squashfs. Without it the job fails in
about 15 s:

```
RuntimeError: cannot cache function '_prepare_msa_arrays_inner':
no locator available for file
'/opt/conda/lib/python3.11/site-packages/boltz/data/feature/featurizer.py'
```

Do not reach for `NUMBA_DISABLE_JIT` instead — that runs the featurizer
interpreted rather than fixing where the cache lands.

**The CCD archive must be extracted in place.** `mols.tar` already carries its
own `mols/` prefix, so it extracts into the cache root directly. Extracting into
a temporary directory and moving the result produces a layout boltz accepts at
startup and then rejects deep inside input processing:

```
ValueError: CCD component ALA not found!
```

## Invocation

Weights are staged once at
`/storage3/fs1/alexander.s.bradley/Active/bio-models/models/boltz/v2.2.1`
(7.8 GB, with `MANIFEST.sha256`) and mounted read-only.

```bash
srun --container-image=$SQSH \
     --container-mounts="$CACHE:/opt/boltz-cache:ro,$JOB:$JOB" \
     --container-workdir="$JOB" \
     bash -lc '
       export PYTHONNOUSERSITE=1
       export NUMBA_CACHE_DIR=$JOB/numba-cache && mkdir -p $NUMBA_CACHE_DIR
       boltz predict $JOB/inputs/ubiquitin.yaml \
         --out_dir $JOB/out --cache /opt/boltz-cache \
         --accelerator gpu --devices 1
     '
```

The public MSA server is never enabled: `--use_msa_server` is not passed, and
MSAs are supplied as precomputed `.a3m` files per chain.
