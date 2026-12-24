"""Build-time checks for the bioreason-pro-2 image.

Runs on a GPU-less, network-free CI runner, so it checks what can be decided
there: the interpreter floor, the pinned versions that upstream's two
environments disagree about, and that the packages import together.

It deliberately does NOT assert anything about torch.cuda.get_arch_list() or
device visibility. Without a driver that list is empty and such an assert
passes vacuously, which is worse than no check. CUDA is checked by major
version here and probed for real on the H100.
"""

import importlib.metadata as im
import sys

EXPECTED = {
    "vllm": "0.27.1",          # upstream's eval extra
    "transformers": "5.15.1",  # ditto; the train extra pins 5.5.0 instead
    "esm": "3.4.0",            # installed with --no-deps
    "torch": "2.13.0",         # whatever vllm 0.27.1 pins
}

failures = []

if sys.version_info < (3, 12):
    failures.append(f"python {sys.version_info[:3]} < 3.12, upstream's declared floor")

for pkg, want in EXPECTED.items():
    try:
        got = im.version(pkg)
    except im.PackageNotFoundError:
        failures.append(f"{pkg} is not installed")
        continue
    if got != want:
        failures.append(f"{pkg} {got} != pinned {want}")
    print(f"{pkg:14s} {got}")

try:
    import torch

    print("torch cuda     ", torch.version.cuda)
    if torch.version.cuda is None:
        failures.append("torch has no CUDA build")
    elif int(torch.version.cuda.split(".")[0]) < 12:
        failures.append(f"torch CUDA {torch.version.cuda} < 12")
except Exception as exc:  # noqa: BLE001
    failures.append(f"torch did not import: {exc}")

# The point of the image: upstream's package and the GO-GPT package it calls
# must import in one interpreter. vllm is checked by metadata only, since
# importing it initializes device state that does not exist on the runner.
for mod in ("bioreason2", "gogpt"):
    try:
        __import__(mod)
        print(f"imported       {mod}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{mod} did not import: {exc}")

if failures:
    print("\nBUILD CHECK FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)

print("\nbuild check passed")
