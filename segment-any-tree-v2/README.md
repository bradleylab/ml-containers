# SegmentAnyTreeV2 on H100

[Upstream source and installation](https://github.com/SmartForest-no/SegmentAnyTreeV2/tree/40f82a84b61d8b921ef19eecc0dbeec4bb49daa2).
This targets Linux amd64, CUDA 12.1, PyTorch 2.5.1 and SM90. The older
segment-any-tree-h100 image runs a different model. The CUDA development
base provides nvcc and Ubuntu 22.04's Python 3.10 for pointops and flash attention.
BuildKit constructs the network offline; that does not test a GPU forward pass.

Mount the upstream FOR-instance v3 checkpoint separately as /data/model.pth; the
Dockerfile removes upstream's weights directory, so --weights is required.
Upstream stores it with Git LFS, so fetch the object from
media.githubusercontent.com rather than cloning, which yields a 134-byte pointer.
Verify SHA-256 045e1ee817257f04592ee6857da6d1860ff9bb5e640b8b8f91c3184f2b1e7fb0
before loading. SMOKE.md has the command. Inside a GPU allocation with a
writable output directory:

    PYTHONNOUSERSITE=1 python -m segmentanytreev2.predict /data/plot.laz --weights /data/model.pth --out /results

The feature branch publishes a candidate tagged with its commit SHA; main
publishes latest. Record the resolved image digest with each run. Refresh
the Compute2 cache in an allocation using a fresh output path:

    enroot import -o "$NEW_CACHE" "docker://ghcr.io#bradleylab/segment-any-tree-v2:$CANDIDATE_SHA"

Check PredInstance and PredSemantic against original point order before editing.
Predictions are not reviewed training labels.
