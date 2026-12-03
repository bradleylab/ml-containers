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
mean-shift baseline value — not their control value, since the mean shift moves
most genes off the control before the model's residual prediction applies.

It also round-trips a two-layer random Gemma 4 model through `from_pretrained`
and asserts `use_kernels is False`, which is what `USE_HUB_KERNELS=NO` in the
Dockerfile buys: without it, `transformers` 5.25 tries to download a fused
activation kernel from the Hub when the real model loads, and offline mode
refuses. The assertion is on the flag rather than on the load succeeding,
because on a CPU with no CUDA device the kernel is never resolved and the load
would succeed either way.

No weights are in the image, so the build never loads CellGemma itself, which is
why the kernel problem reached a GPU job before anything caught it.

## 2. Compute2, H100

Fill the weight cache once, then run the model card's two examples in a GPU job.
The cache is shared, so the fetch is a CPU job and the GPU job only reads it.

```bash
JOB=/storage3/fs1/alexander.s.bradley/Active/c2_jobs/cellgemma-h100
CACHE=/storage3/fs1/alexander.s.bradley/Active/hf-cache

srun -A compute2-alexander.s.bradley \
  -p general-cpu \
  --cpus-per-task=8 --mem=32G \
  --export=ALL,NVIDIA_VISIBLE_DEVICES=void \
  --container-image=$JOB/bradleylab+cellgemma+v1.sqsh \
  --container-mounts=$CACHE:$CACHE \
  bash -c "HF_HOME=$CACHE cellgemma-fetch-weights"
```

`NVIDIA_VISIBLE_DEVICES=void` belongs on `srun`, not in the container command.
The image inherits the variable from its CUDA base, so enroot runs its nvidia
hook, and on a CPU node with no driver that hook fails before the command runs:
`nvidia-container-cli: initialization error: nvml error: driver not loaded`.
The hook reads the job environment, so `--export` reaches it in time.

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
it, and inside the container an image's own `ENV` wins over Pyxis `--export`.
That is the opposite of the fetch job's `NVIDIA_VISIBLE_DEVICES`, and the two
are not in conflict — enroot's nvidia hook runs before the container exists, so
it sees what `--export` set, while `HF_HOME` is read by a process inside the
container, where the image's value has already replaced it.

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
  overlap. Compare a gene the model did not name against the
  `mean_shift_baseline` column, not `control`.
- The model interleaves the two lists, `+GENE -GENE +GENE -GENE`, so a run that
  reaches the token ceiling reports the same count up and down by construction.
  Equal round numbers there are the format, not a finding.
- Panobinostat is an HDAC inhibitor and MYC is a transcription factor whose
  knockdown is well characterized in K562, so the top-ranked genes are worth
  reading rather than only counting. The paper's own validation is of this kind.

Output is stochastic at temperature 0.7. `--seed` (default 0) makes a rerun
match on the same hardware and software, but the numbers are not the model
card's benchmark figures: those come from held-out splits that the Hugging Face
repository does not ship, so this job cannot reproduce the Pearson Δ table.

## 3. Recorded run

One H100 80GB HBM3, image `v1`, weights at revision `6212145`, seed 0.

| | tokens | wall time | up | down | distinct genes |
|---|---|---|---|---|---|
| Panobinostat 0.5 µM, `tahoe` | 8,192 (the ceiling) | 325 s | 2,048 | 2,048 | 3,520 |
| MYC knockdown, `k562` | 931 | 37 s | 213 | 252 | 462 |

`SELFTEST OK` and `CARD EQUIVALENCE OK` both on the node: 6/6 arrays matched on
a `tahoe` cell and a `k562` cell. No signed token fell outside the gene list in
either run, the up and down lists did not overlap, predicted expression was
finite and non-negative throughout, and every gene the model did not name
equalled its mean-shift baseline exactly (16,200 of 16,200 and 17,776 of
17,776).

The same two predictions, run twice on different nodes — once with
`USE_HUB_KERNELS=NO` and once with `use_kernels=False` passed in code — produced
byte-identical output files, so the two routes share a code path and the seed
reproduces across nodes.

The Panobinostat run hit the 8,192-token ceiling, so its ranked list is cut off
rather than finished, and 576 of its 4,096 signed tokens repeat a gene already
named. A longer list needs a higher `--max-new-tokens` than the card's value.

The top-ranked genes are the first evidence the pipeline is wired to the model
correctly, and both read as expected for the perturbation. Panobinostat, an HDAC
inhibitor, put `H3-3B`, `HSP90AA1` and `H1-0` at the top of the up list and
`MDM2`, `CA12` and `SMAD3` at the top of the down list. The MYC knockdown in
K562, an erythroleukemia line, returned an erythroid signature — `GYPB`,
`BLVRB`, `HBZ`, `ALAS2`, `SLC25A37`, `HEMGN`, `HBG2` — against a down list of
proliferation and ribosome-biogenesis genes, with `MYC` itself among them.
