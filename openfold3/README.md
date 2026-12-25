# openfold3 — fully open biomolecular structure prediction

AlphaFold3-architecture co-folding of proteins, nucleic acids, ligands and
modified residues, from the AlQuraishi Lab at Columbia and the OpenFold
consortium.

- Upstream: https://github.com/aqlaboratory/openfold-3 (tag `0.5.1`, 2026-10-28)
- Documentation: https://openfold-3.readthedocs.io/en/latest/
- Parameters: OpenFold3 parameter sets, resolved at inference time
- Paper: OpenFold3-preview-2 technical report,
  https://portal.openfold.omsf.io/reports/of3p2_technical_report.pdf

## Why this image exists alongside `alphafold3`

Both predict biomolecular complex structures, and the licensing is the whole
difference. AlphaFold 3's parameters come under a use restriction and a request
process; OpenFold3 releases **code and model parameters alike under Apache-2.0**,
for academic and commercial use. Nothing in this image carries a gate, and
derived outputs carry no upstream condition. Where the two disagree on a
structure, that is a result worth keeping rather than a defect.

Upstream describes the current release as a research preview.

## Image tag

`ghcr.io/bradleylab/openfold3:latest` (also `:v1`, `:0.5.1-cuda12`)

## Contents

The entire dependency tree — CUDA 12 toolkit, cuDNN, CUTLASS, PyTorch,
DeepSpeed, cuEquivariance — is installed by **pixi from upstream's committed
`pixi.lock`**, in the `openfold3-cuda12` environment, rather than assembled by
hand on an `nvidia/cuda` base. That is upstream's own supported build path
(`docker/Dockerfile.pixi`), so the image reproduces from their lockfile and
does not drift from it on an update.

The one deviation from upstream's file: a `source` stage clones the pinned tag,
because this repository's build context is `openfold3/` and not the upstream
tree. Stage structure, pixi version, environment name and the activation
mechanism are upstream's unchanged.

`TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"` — A100 and H100 both covered.
`PYTHONNOUSERSITE=1` is set because Compute2 bind-mounts `$HOME` into the
container, where a stale `~/.local` otherwise shadows the image's own packages.

The image activates the pixi environment through its `ENTRYPOINT`, so a command
given to `srun`/`docker run` executes inside the environment with no manual
`source` step.

## Hardware

Upstream's own support matrix (`pixi.toml`) records, for the CUDA 12
environment, **A100 as working and H100 as "to test"**. Compute2's `general-gpu`
partition allocates H100s, so a run here is not a reproduction of a published
result — it is the first evidence either way. Whatever it shows is recorded in
`SMOKE.md` with the job id.

## Weights

Not baked. `setup_openfold` downloads the parameter set, which needs network
access, so it runs on a login node and the result is staged once on Storage3 —
never fetched again from inside a GPU job. Parameter sets are keyed to a release
range; see upstream's parameters reference for which file a given release
resolves.

## MSAs

OpenFold3's quick-start points `run_openfold` at the public ColabFold MSA
server. **That route is not used here.** Compute nodes have no outbound network,
and sending query sequences to a third-party server is not something a structure
job should do silently. The two local options are a precomputed MSA supplied
with the query, or the JackHMMER/hhblits pipeline following the AlphaFold 3
protocol, which can read the reference databases already staged for the
`alphafold3` image at
`/storage3/fs1/alexander.s.bradley/Active/alphafold3/databases/current`
(BFD, MGnify clusters, UniRef90, UniProt, PDB seqres, Rfam, RNAcentral, NT-RNA).

## Running on Compute2

The verified invocation, with its job id, measured GPU memory and runtime,
is in [SMOKE.md](SMOKE.md).

## Example inputs

Upstream ships query JSON for the common cases in
`examples/example_inference_inputs/` inside the image at `/opt/openfold3`:
single protein (`query_ubiquitin.json`), homomer, multimer, cyclic multimer,
protein-ligand, pocket-constrained protein-ligand, and DNA with a
post-translational modification.
