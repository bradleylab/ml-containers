# cellgemma

CellGemma (Google DeepMind, 2026) predicts how a single cell's gene expression
responds to a perturbation: a small-molecule drug, a CRISPR knockdown or
activation, a cytokine or a clinical treatment. It is Gemma 4 E4B (8 B parameters
with embeddings, 4.5 B effective, 42 layers) with about 20,000 human
protein-coding gene symbols added to the vocabulary as single tokens. It was
pretrained on unperturbed single-cell RNA-seq from CELLxGENE, the Human Cell
Atlas and scBaseCount, then fine-tuned on ten public perturbation datasets:
Tahoe-100M, SciPlex 3, EmeraldBay and LINCS L1000 (small molecules); Norman
CRISPRa, Nadig & Replogle Perturb-seq (HepG2, Jurkat, K562, RPE1) and the
Virtual Cell Challenge (genetic perturbations); Parse 10M PBMC and Dong PBMC
(cytokines); and TISCH2 clinical cohorts.

The model works in two stages:

1. **CellGemma** reads a control cell's top 1,000 expressed genes, the
   dataset's average response (the "mean shift") and a description of the
   perturbation. It writes a ranked list of genes that move up (`+GENE`) or down
   (`-GENE`) *beyond* that average response.
2. **An ExpressionDecoder**, a small MLP trained for one dataset, turns that
   ranked list into a predicted expression value and log-fold change for every
   gene. The repository has 13: `tahoe`, `l1000`, `emeraldbay`, `sciplex`,
   `hepg2`, `jurkat`, `k562`, `rpe1`, `vcc`, `norman`, `parse`, `dong`, `tisch`.

The model card reports Pearson Δ on 32 held-out splits across the ten datasets,
against the mean-shift baseline alone: for example 0.56 against 0.26 on Tahoe
unseen perturbations, 0.45 against 0.34 on K562 unseen knockdowns, and 0.55
against 0.48 on Norman pairs with both genes unseen.

Model: [google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b) @
`6212145` ·
Report: [Predicting Transcriptional Responses to Diverse Perturbations with
CellGemma](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf) ·
License: Apache-2.0

Pull: `ghcr.io/bradleylab/cellgemma:v1` (also `:latest`, `:torch2.14-cu126`).
amd64 only. The model runs in bf16 and needs a GPU in practice; one 8,192-token
generation is a long run on a CPU.

## Weights

The weights are not in the image. Download them once into a Hugging Face cache
and point every run at it:

```bash
HF_HOME=/path/to/hf-cache cellgemma-fetch-weights
```

This takes 15.5 GB (three bf16 shards, plus the tokenizer, decoders, bundled
control cells and gene descriptions), all at revision `6212145`, and checks every
Git LFS file against the SHA-256 the Hub records for it. The image sets
`HF_HUB_OFFLINE=1`, so a run with a missing cache fails at load instead of
downloading.

## Run it

### A drug, on a bundled control cell

```bash
cellgemma-predict \
  --decoder tahoe \
  --control-cell 0 \
  --drug Panobinostat \
  --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' \
  --concentration '0.5 uM' \
  --out results/panobinostat
```

### A single-gene knockdown, on your own cell

```bash
cellgemma-predict \
  --decoder k562 \
  --baseline my_cell.tsv \
  --knockdown MYC \
  --out results/myc
```

`--knockdown` describes the gene with its sentence from `kg_sentences.json`,
as the model card says to, rather than the bare symbol.

### Anything else

Cytokines, clinical treatments and combinations go in a text file, written as
the model card's "Describing Perturbations" section says, and are used verbatim:

```bash
cellgemma-predict --decoder parse --baseline pbmc.tsv --perturbation-text ifng.txt --out results/ifng
```

The card describes these formats in words but gives no exact example, and the
official demo app covers only drugs and single knockdowns, so the image does not
build them for you.

### Outputs

| File | Contents |
|---|---|
| `<out>.txt` | The model's raw output |
| `<out>.genes.tsv` | Parsed genes in rank order: direction, rank within that direction, gene |
| `<out>.expression.tsv` | For every gene: control, mean-shift baseline, predicted expression, log-fold change |
| `<out>.json` | Model revision, decoder, seed, sampling settings, token count, generation time, genes kept and discarded, and the full prompt |

Signed tokens that are not in the baseline's gene list are discarded, as the
card says; the JSON records how many.

### On Compute2

```bash
srun -A compute2-alexander.s.bradley \
  -p general-gpu \
  --gpus=1 \
  --container-image=ghcr.io#bradleylab/cellgemma:v1 \
  --container-mounts=/storage3/fs1/alexander.s.bradley:/storage3/fs1/alexander.s.bradley \
  bash -c 'HF_HOME=/storage3/fs1/alexander.s.bradley/Active/hf-cache cellgemma-predict ...'
```

Set `HF_HOME` inside the container command: Pyxis does not let `--export`
override a variable the image sets.

### From Python

For a screen over many perturbations, load the model once and loop. Everything
in `cellgemma_lib` (on the image's `PYTHONPATH`) follows the model card's code.

```python
import transformers
import cellgemma_lib as cg

tokenizer, model = cg.load_model()
decoder, mean_deltas = cg.load_decoder("tahoe")
genes, control = cg.control_cell("tahoe", 0)
baseline = cg.mean_shift_baseline(genes, control, mean_deltas)
gene_index = {g: i for i, g in enumerate(genes)}

for name, smiles in drugs:
    prompt = cg.build_prompt(cg.drug_perturbation(name, smiles, "0.5 uM"), baseline)
    transformers.set_seed(cg.SEED)
    text, n_tokens = cg.generate(tokenizer, model, prompt, cg.TEMPERATURE, cg.MAX_NEW_TOKENS)
    up, down = cg.parse_genes(text, gene_index)
    expression, lfc = cg.reconstruct(up, down, baseline, decoder)
```

## Preparing a baseline

`--baseline` takes a tab-separated file with a header row and columns `gene` and
`expression`. Prepare it the way the training data was, per the model card:
pseudobulk the raw counts, keep protein-coding genes, library-size normalize and
apply `log1p`, with uppercase HGNC symbols. The card does not give the
normalization target or how cells are grouped for pseudobulking, so those are
yours to choose and report.

Every gene in the file must have an entry in the decoder's
`mean_delta_global.json`; the command stops and names the first few that do not,
rather than dropping them. Pick the decoder that matches your assay, cell
context and normalization. The card notes that decoders do not carry across
assays with different normalization or sequencing technology (bulk L1000 versus
single-cell, for example) and need retraining on matched data for a new assay.

## Choices made in this recipe

- **The model card's code, unchanged.** Prompt template, preamble, gene ranking,
  output parsing and decoder are the card's, and on the bundled control cells
  this module gives the same prompt and the same decoded expression, bit for
  bit, as the card's code (`smoke/card_equivalence.py`).
- **Sampling.** `do_sample=True`, temperature 0.7 and up to 8,192 new tokens,
  which the card says match its evaluation. The card does not set `top_k` or
  `top_p`, so the repository's `generation_config.json` supplies them (64 and
  0.95). Output is stochastic; `--seed` (default 0) makes a run repeatable on
  the same hardware and software.
- **SMILES used as given.** The card passes SMILES through unchanged. The demo
  app canonicalizes them with RDKit first; this image does not.
- **Strict gene matching.** The card's code requires a mean delta for every
  baseline gene; the demo app fills missing ones with zero. This image follows
  the card and stops.
- **Hub kernels off (`USE_HUB_KERNELS=NO`).** `transformers` 5.25 kernelizes by
  default and downloads a fused activation kernel from the Hub when a model
  loads, which this image's offline mode refuses. The variable is transformers'
  own switch for that, so the model runs its reference PyTorch path and a run
  needs no network. Setting it in the image rather than passing
  `use_kernels=False` keeps `load_model` a verbatim copy of the card's code and
  covers any other way into the container. `cellgemma-selftest` asserts the
  switch took effect; the kernel is an optimization, so the arithmetic is the
  reference implementation's either way.
- **Stack.** `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` (Python 3.12),
  with `transformers` 5.25.0 — the release current when CellGemma came out, and
  the first that carries the Gemma 4 text model with the per-layer head sizes
  and proportional RoPE this config uses. Nothing is compiled, so the runtime
  base is enough. Every package is pinned in `requirements.lock.txt`.
- **Not included:** the training and benchmark datasets, the held-out splits
  behind the card's Pearson Δ table, RDKit (the demo app uses it to draw
  molecules), and any preprocessing from raw counts.

## License

Code and weights are Apache-2.0. The image holds no training or benchmark data.

Google's model card states that CellGemma is for research only and must not be
used for clinical diagnosis, patient care or medical decisions, and that
predictions are statistical patterns from high-throughput screens that need
laboratory validation before they are treated as biology.

## Build-time check

The build runs `cellgemma-selftest` on the CPU with the network disabled. It
imports the Gemma 4 text model from `transformers`, then runs the mean-shift
baseline, the prompt builder, the output parser and an untrained
ExpressionDecoder on a five-gene synthetic cell: the prompt's five sections come
out in the card's order, zero-expressed genes are left out of the gene lists,
unknown genes are discarded from the output, predicted expression stays finite
and non-negative, and genes the model did not name keep their baseline value.
Loading CellGemma itself needs the weight cache and a GPU — see `SMOKE.md`.

`smoke/card_equivalence.py` is the check behind the claim that this module
matches the model card's code. It runs the card's own functions and this
module's side by side on the bundled control cells and requires the prompts to
be equal and the decoded expression and log-fold change to be identical arrays.
It needs the weight cache (for the decoders and control cells, not the model)
and runs on the CPU.

## Citation

Google publishes no BibTeX entry for CellGemma. The report is:

> Predicting Transcriptional Responses to Diverse Perturbations with CellGemma.
> Google DeepMind, 2026.
> https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf

The datasets behind the fine-tuned model have their own citations; the model
card lists them.
