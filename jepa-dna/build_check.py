"""Build-time check for the jepa-dna image.

Runs on the GitHub Actions runner: no GPU, no network, and no checkpoint (the
released weights are non-commercial and are never baked in). It therefore
verifies the install, not the model.

The import pair is the point of this check. JEPA-DNA's entry point imports
gfmbench_api from a sibling checkout rather than an installed package, and the
two repos are pinned independently — a JEPA-DNA commit from 2026-07 against
GFMBench-api v1.0.1 from 2026-10. Importing both is what establishes that the
pinned pair actually works together; nothing else in the build would notice if
it did not.

The Python floor is the second point. Upstream's README says python=3.10 while
its requirements.txt pins numpy==2.3.4, which needs >=3.11. Asserting the floor
means that conflict cannot resolve quietly to an older numpy.

Deliberately absent: any assertion on torch.cuda.get_arch_list(), which is empty
on a driver-less runner and would pass vacuously.
"""

import importlib.metadata as im
import os
import sys

import torch

EXPECTED_TORCH = os.environ["BASE_TORCH_VERSION"]

# Pins from upstream's requirements.txt that this image depends on holding.
# numpy is the decisive one. GFMBench-api v1.0.1 pins numpy==1.26.4 and JEPA-DNA
# pins numpy==2.3.4 — exact, mutually exclusive pins, so the install order alone
# decides which survives. Asserting 2.3.4 here is what keeps that a decision
# (the model's pin wins) instead of a side effect of which file ran last. The
# first build of this image failed exactly here, on numpy 1.26.4.
EXPECTED_PINS = {
    "numpy": "2.3.4",
    "transformers": "4.57.1",
    "tokenizers": "0.22.2",
}

failures = []

print(
    f"python {sys.version.split()[0]} | torch {torch.__version__} "
    f"| torch.version.cuda {torch.version.cuda} "
    + " | ".join(f"{p} {im.version(p)}" for p in sorted(EXPECTED_PINS))
)

if sys.version_info < (3, 11):
    failures.append(
        f"python {sys.version.split()[0]} < 3.11, which numpy 2.3.4 requires; "
        "upstream's README suggests 3.10 and its own pin contradicts it"
    )

if not torch.__version__.startswith(EXPECTED_TORCH):
    failures.append(
        f"torch {torch.__version__} is not the base image's {EXPECTED_TORCH} — "
        "a requirement replaced it, and with it the CUDA build"
    )

if torch.version.cuda is None:
    failures.append("torch is a CPU-only build")
elif int(torch.version.cuda.split(".")[0]) < 12:
    failures.append(f"torch CUDA {torch.version.cuda} < 12")

for pkg, want in EXPECTED_PINS.items():
    got = im.version(pkg)
    if got != want:
        failures.append(f"{pkg} {got} != pinned {want}")

# Both trees must import from PYTHONPATH, neither being an installed package.
for mod in ("jepa_dna", "gfmbench_api"):
    try:
        __import__(mod)
        print(f"import {mod}: ok")
    except Exception as exc:  # noqa: BLE001 -- report any import failure verbatim
        failures.append(f"import {mod} failed: {type(exc).__name__}: {exc}")

if failures:
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    sys.exit(1)

print("build check passed")
