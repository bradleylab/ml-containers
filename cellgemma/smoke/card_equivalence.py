#!/usr/bin/env python
"""Check that cellgemma_lib matches the model card's own code.

    python card_equivalence.py

Runs the card's "Getting Started" functions and this image's module side by side
on the bundled control cells, and requires the prompts to be equal and the
decoded expression and log-fold change to be identical arrays. CellGemma itself
is never loaded, so this needs the weight cache (for the decoders, control cells
and gene descriptions) but no GPU.

The card's code is reproduced below as published, with one change: every
hf_hub_download call passes the revision pinned in cellgemma_lib, so both sides
read the same files. Not copied into the image; run it with this folder mounted.
"""

import json
import sys

import cellgemma_lib as cg
import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download

# Control cells of each dataset that has them, and a perturbation in that
# dataset's style. The text is never sent to a model here, only formatted.
CASES = (
    ("tahoe", 3, "Drug name: A\nDrug SMILES: C\nConcentration: 1 uM"),
    ("k562", 7, "Gene knockdown: MYC"),
)
RANKED_GENES = 40


def load_hf_json(filename: str):
    with open(hf_hub_download(cg.MODEL_ID, filename, revision=cg.REVISION), encoding="utf-8") as f:
        return json.load(f)


def card_load_decoder(name: str):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = cg.ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(cg.MODEL_ID, f"decoders/{name}/model.safetensors", revision=cg.REVISION)
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def card_load_control_cell(controls_all, dataset: str, cell_idx: int, mean_deltas: dict):
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cell = controls["cells"][cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline


def card_top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def card_build_prompt(perturbation_text, genes, ctrl_expr, baseline) -> str:
    return (
        f"{cg.PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {card_top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {card_top_genes(baseline, genes)}\n"
        "Target: "
    )


def card_parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def card_reconstruct(text, genes, ctrl_expr, baseline, decoder):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = card_parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr


def synthetic_output(genes: list[str], control: np.ndarray) -> str:
    """A model-shaped output: the most expressed genes up, the next ones down.

    One name that is not a gene is included, because both sides are expected to
    discard it.
    """
    order = np.argsort(control)
    up = [genes[i] for i in order[-RANKED_GENES:]]
    down = [genes[i] for i in order[-2 * RANKED_GENES : -RANKED_GENES]]
    return " ".join([f"+{g}" for g in up] + [f"-{g}" for g in down] + ["+NOTAGENE"])


def main() -> None:
    controls_all = load_hf_json("controls_sample.json")
    failures = []
    for dataset, cell_idx, perturbation in CASES:
        card_decoder, card_deltas = card_load_decoder(dataset)
        genes, control, baseline = card_load_control_cell(controls_all, dataset, cell_idx, card_deltas)

        lib_decoder, lib_deltas = cg.load_decoder(dataset)
        lib_genes, lib_control = cg.control_cell(dataset, cell_idx)
        lib_baseline = cg.mean_shift_baseline(lib_genes, lib_control, lib_deltas)

        output = synthetic_output(genes, control)
        card_expr, card_lfc = card_reconstruct(output, genes, control, baseline, card_decoder)
        up, down = cg.parse_genes(output, {g: i for i, g in enumerate(lib_genes)})
        lib_expr, lib_lfc = cg.reconstruct(up, down, lib_baseline, lib_decoder)

        checks = {
            "genes": genes == lib_genes,
            "baseline": np.array_equal(baseline, lib_baseline.shifted),
            "prompt": card_build_prompt(perturbation, genes, control, baseline)
            == cg.build_prompt(perturbation, lib_baseline),
            "parsed": (up, down) == card_parse_genes(output, {g: i for i, g in enumerate(genes)}),
            "expression": np.array_equal(card_expr, lib_expr),
            "lfc": np.array_equal(card_lfc, lib_lfc),
        }
        bad = [name for name, ok in checks.items() if not ok]
        failures += [f"{dataset}: {name}" for name in bad]
        print(
            f"{dataset} cell {cell_idx}: {len(checks) - len(bad)}/{len(checks)} match ({len(up)} up, {len(down)} down)"
        )

    if failures:
        sys.exit("differs from the model card: " + ", ".join(failures))
    print("CARD EQUIVALENCE OK")


if __name__ == "__main__":
    main()
