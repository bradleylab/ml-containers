# cellgemma — smoke test

## 1. Build (GitHub Actions)

The build ends with `cellgemma-selftest`, run on the CPU with the network
disabled. It imports the Gemma 4 text model from `transformers`, then runs the
image's own code on a five-gene synthetic cell: the mean-shift baseline, the
prompt builder, the output parser and an untrained ExpressionDecoder. It checks
that the prompt's five sections come out in the model card's order and end with
`Target: `, that zero-expressed genes are left out of the gene lists, that
unknown gene names are discarded from the output, that predicted expression is
finite and non-negative, and that genes the model did not name keep their
baseline value.

No weights are in the image, so the build never loads CellGemma itself.

## 2. Compute2, H100

Fill the weight cache once, then run the model card's two examples in a GPU job.
The cache is shared, so the fetch is a CPU job and the GPU job only reads it.

```bash
JOB=/storage3/fs1/alexander.s.bradley/Active/c2_jobs/cellgemma-h100
CACHE=/storage3/fs1/alexander.s.bradley/Active/hf-cache

srun -A compute2-alexander.s.bradley \
  -p general-cpu \
  --cpus-per-task=8 --mem=32G \
  --container-image=$JOB/bradleylab+cellgemma+v1.sqsh \
  --container-mounts=$CACHE:$CACHE \
  bash -c "NVIDIA_VISIBLE_DEVICES=void HF_HOME=$CACHE cellgemma-fetch-weights"
```

That prints how many of the repository's Git LFS files match the SHA-256 the Hub
records for them at the pinned revision, and exits non-zero on any mismatch.
The download is 15.5 GB.

```bash
srun -A compute2-alexander.s.bradley \
  -p general-gpu \
  --gpus=1 --cpus-per-task=8 --mem=64G \
  --container-image=$JOB/bradleylab+cellgemma+v1.sqsh \
  --container-mounts=$JOB:$JOB,$CACHE:$CACHE \
  bash -c "
    export HF_HOME=$CACHE
    cellgemma-selftest &&
    python $JOB/card_equivalence.py &&
    cellgemma-predict --decoder tahoe --control-cell 0 \
      --drug Panobinostat \
      --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' \
      --concentration '0.5 uM' \
      --out $JOB/out/panobinostat &&
    cellgemma-predict --decoder k562 --control-cell 0 \
      --knockdown MYC \
      --out $JOB/out/myc-knockdown"
```

`card_equivalence.py` is `smoke/card_equivalence.py` from this folder, copied
into the job folder. Set `HF_HOME` inside the container command: the image sets
it, and Pyxis `--export` loses to an image's own `ENV`.

Both runs use the two examples the model card's "Getting Started" section ends
with — Panobinostat at 0.5 µM on a Tahoe cell, and a MYC knockdown on a K562
cell — so their output is comparable with the card's.

What to check:

- `cellgemma-selftest` prints `SELFTEST OK`. It is the same CPU check the build
  ran, repeated here against the real `transformers` on the node.
- `card_equivalence.py` prints `CARD EQUIVALENCE OK`: on the bundled control
  cells, the image's module produces the same prompt as the card's code and
  decodes to identical expression and log-fold-change arrays.
- Each `cellgemma-predict` run prints the token count, the wall time, the device
  (expect an H100), how many genes came back up and down, and how many signed
  tokens were discarded for not being in the gene list. Then, in `<out>.json`
  and the two TSVs: the predicted expression is finite and non-negative, the
  log-fold changes are not all zero, and the up and down gene lists do not
  overlap.
- Panobinostat is an HDAC inhibitor and MYC is a transcription factor whose
  knockdown is well characterized in K562, so the top-ranked genes are worth
  reading rather than only counting. The paper's own validation is of this kind.

Output is stochastic at temperature 0.7. `--seed` (default 0) makes a rerun
match on the same hardware and software, but the numbers are not the model
card's benchmark figures: those come from held-out splits that the Hugging Face
repository does not ship, so this job cannot reproduce the Pearson Δ table.
