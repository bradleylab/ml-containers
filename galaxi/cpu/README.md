# galaxi (CPU)

This image identifies and quantifies the minerals in a powder X-ray
diffraction pattern on CPU:

1. GALAXI's per-phase detectors score the pattern;
2. Dara refines the candidate phases with the BGMN engine;
3. powdR quantifies the phases kept, by full pattern summation.

The `galaxi` image in the folder above is for training: CUDA, torch 2.5.1, no
R. This one is for analysis, and its versions are those of the Compute2
environment that produced the lab's evaluated results.

## Versions

`requirements.txt` and `r-packages.txt` are that environment's record:

- Python 3.11.14 with torch 2.14.0, GALAXI at commit `eb88287`, and Dara
  (`dara-xrd` 1.1.4) from commit `e95eace` of the
  [cuzno200161/dara](https://github.com/cuzno200161/dara) fork;
- R 4.5.2 with powdR 1.3.0. The imports come from the Posit Package Manager
  CRAN snapshot of 2026-09-30. powdR has left active CRAN, so it comes from
  the CRAN archive and is checked against its SHA-256.

The build fails if any installed Python or R package differs from the record.

One difference is intended. torch is the CPU build (`2.14.0+cpu`), where
Compute2 has the CUDA 13.0 build, and the CUDA-only `nvidia-*` and `triton`
packages are left out. Whether the CPU build gives the same answers is tested
by running a pattern whose Compute2 result is known. The image is not used for
results until that test passes.

## BGMN

Dara downloads BGMN on first use from an unversioned address. This image
fetches it at build time instead, so a run needs no network. The build checks
the archive and the `bgmn` binary against those that ran on Compute2.

The archive carries no license file, and BGMN's terms for redistribution have
not been checked. Until they are, the image is published only to a private
registry (next section).

## Where it is published

Unlike the other images here, this one is not published to GHCR. The workflow
pushes it to a private Amazon ECR repository, `fossettlab-xrd/galaxi` in
us-east-2, tagged `v2-cpu-<commit>`. Tags there cannot be overwritten. The
image runs on AWS Fargate.

## What is supplied at run time

The image holds software only. These are supplied when it runs, mounted or
copied in:

- the detector weights: 82 detectors, 23 GB;
- their reference structures;
- the analysis scripts.

Nothing in the image is specific to one set of detectors.

## Status

Experimental, and not yet built. The R check compares every package in the
record, including recommended packages such as MASS and Matrix that R itself
ships. A mismatch there fails the first build, and is fixed by installing the
recorded version.
