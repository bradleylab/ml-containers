"""Build-time check for the openfold3 image.

Runs on the GitHub Actions runner: no GPU, no network. It therefore verifies
only what that environment can actually decide — that the package imports, that
its version is the pinned one, that the CLI entry point exists, and that torch
is a CUDA 12 build. Whether the image can reach an H100 is settled by the
Compute2 run recorded in SMOKE.md, not here.

Deliberately absent: any assertion on torch.cuda.get_arch_list(). With no
driver loaded that list is empty, so asserting sm_90 against it would pass
vacuously and prove nothing.
"""

import importlib.metadata as im
import os
import sys

import torch

import openfold3  # noqa: F401  -- imported for its side effect: it must load

EXPECTED_VERSION = os.environ["OPENFOLD3_VERSION"]

scripts = {e.name for e in im.entry_points(group="console_scripts")}

print(
    f"openfold3 {im.version('openfold3')} | torch {torch.__version__} "
    f"| torch.version.cuda {torch.version.cuda} | numpy {im.version('numpy')} "
    f"| fold entry points {sorted(s for s in scripts if 'fold' in s)}"
)

failures = []

if im.version("openfold3") != EXPECTED_VERSION:
    failures.append(
        f"openfold3 {im.version('openfold3')} != pinned {EXPECTED_VERSION}"
    )

if torch.version.cuda is None:
    failures.append("torch is a CPU-only build; the cuda12 pixi env did not install")
elif int(torch.version.cuda.split(".")[0]) < 12:
    failures.append(f"torch CUDA {torch.version.cuda} < 12")

if "run_openfold" not in scripts:
    failures.append(f"run_openfold entry point missing; have {sorted(scripts)}")

if failures:
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    sys.exit(1)

print("build check passed")
