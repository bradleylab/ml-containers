"""CellGemma inference, as given in the google/cellgemma-e4b model card.

Stage 1, the language model, writes a ranked list of residual differentially
expressed genes (+GENE up, -GENE down) relative to a dataset's mean shift.
Stage 2, that dataset's ExpressionDecoder, turns the ranked list into predicted
expression and log-fold change. Every function below follows the model card's
"Getting Started" code; the prompt template, preamble and sampling settings are
copied from it word for word, because the card states that changing them can
degrade predictions.

Model card: https://huggingface.co/google/cellgemma-e4b
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

MODEL_ID = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"

DECODERS = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# The card's "Best Practices": top 1,000 genes per gene list, and the sampling
# configuration that "matches the evaluation setup". top_k and top_p are not
# passed, so the repository's generation_config.json supplies them.
TOP_GENES = 1000
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 8192
SEED = 0

# Decoder features: is_up, rank, n_up, n_down, then the card's one-hot for the
# "mean_global residual task".
RESIDUAL_TASK_ONE_HOT = (0.0,) * 7 + (1.0,)
FEATURE_WIDTH = 4 + len(RESIDUAL_TASK_ONE_HOT)


def hub_file(filename: str) -> Path:
    """Path to one file of the pinned model revision (from the HF cache)."""
    return Path(hf_hub_download(MODEL_ID, filename, revision=REVISION))


def load_hub_json(filename: str):
    with open(hub_file(filename), encoding="utf-8") as f:
        return json.load(f)


def load_model(device_map: str = "auto"):
    """Tokenizer and bf16 model at the pinned revision, as in the model card."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, device_map=device_map, dtype=torch.bfloat16
    ).eval()
    return tokenizer, model


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline.

    Copied from the model card. The raw output goes through an ELU-like
    activation scaled by the control expression, so baseline + delta is never
    negative.
    """

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str) -> tuple[ExpressionDecoder, dict[str, float]]:
    """The named ExpressionDecoder and its global mean deltas (gene -> delta)."""
    if name not in DECODERS:
        raise ValueError(f"unknown decoder {name!r}; choose from {', '.join(DECODERS)}")
    cfg = load_hub_json(f"decoders/{name}/config.json")
    if cfg["input_dim"] != FEATURE_WIDTH:
        raise ValueError(f"decoder {name} expects {cfg['input_dim']} features, this code builds {FEATURE_WIDTH}")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    decoder.load_state_dict(safetensors.torch.load_file(hub_file(f"decoders/{name}/model.safetensors")))
    mean_deltas = load_hub_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), {k.upper(): float(v) for k, v in mean_deltas.items()}


@dataclass(frozen=True)
class Baseline:
    """One control cell: its genes, its expression and the mean-shift baseline."""

    genes: list[str]
    control: np.ndarray
    shifted: np.ndarray


def control_cell(dataset: str, index: int) -> tuple[list[str], np.ndarray]:
    """Genes and expression of one bundled control cell (controls_sample.json)."""
    controls_all = load_hub_json("controls_sample.json")
    if dataset not in controls_all:
        raise ValueError(f"controls_sample.json has control cells for {', '.join(controls_all)} only")
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    return genes, np.array(controls["cells"][index]["expression"], dtype=np.float32)


def read_expression_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Genes and expression from a tab-separated file with columns gene, expression.

    The values must already be prepared as the card describes: pseudobulked,
    protein-coding genes only, library-size normalized, log1p.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or not {"gene", "expression"} <= rows[0].keys():
        raise ValueError(f"{path}: expected a header row with columns 'gene' and 'expression'")
    genes = [r["gene"].strip().upper() for r in rows]
    if len(set(genes)) != len(genes):
        raise ValueError(f"{path}: gene symbols repeat")
    return genes, np.array([float(r["expression"]) for r in rows], dtype=np.float32)


def mean_shift_baseline(genes: list[str], control: np.ndarray, mean_deltas: dict[str, float]) -> Baseline:
    """max(0, control + mean_delta_global), as in the card's load_control_cell."""
    missing = [g for g in genes if g not in mean_deltas]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(genes)} genes have no mean delta in this decoder "
            f"(first: {', '.join(missing[:5])}); restrict the baseline to the decoder's genes"
        )
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    return Baseline(genes, control, np.maximum(0.0, control + mean_vec))


def top_genes(v: np.ndarray, genes: list[str], k: int = TOP_GENES) -> str:
    """The top-k expressed genes, highest first, as a sentence."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, baseline: Baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(baseline.control, baseline.genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline.shifted, baseline.genes)}\n"
        "Target: "
    )


def drug_perturbation(name: str, smiles: str, concentration: str) -> str:
    """Small-molecule description; concentration carries its units, e.g. '0.5 uM'."""
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {concentration}"


def knockdown_perturbation(gene: str, kg_sentences: dict[str, str]) -> str:
    """Single-gene knockdown, described by the gene's knowledge-graph sentence."""
    symbol = gene.strip().upper()
    if symbol not in kg_sentences:
        raise ValueError(f"{symbol} has no entry in kg_sentences.json")
    return f"Gene knockdown: {kg_sentences[symbol].strip()}"


def generate(tokenizer, model, prompt: str, temperature: float, max_new_tokens: int) -> tuple[str, int]:
    """Ranked residual DEGs (+GENE / -GENE), and the number of tokens generated."""
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
    new_tokens = outputs[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), len(new_tokens)


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Known upregulated and downregulated genes, in the model's order."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    return [g for g in up if g in gene_to_idx], [g for g in down if g in gene_to_idx]


def reconstruct(up: list[str], down: list[str], baseline: Baseline, decoder: ExpressionDecoder):
    """(predicted_expr, predicted_lfc) from the ranked genes, via the ExpressionDecoder."""
    gene_to_idx = {g: i for i, g in enumerate(baseline.genes)}
    residual_vec = np.zeros_like(baseline.shifted)
    if up or down:
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + list(RESIDUAL_TASK_ONE_HOT))
                ctrl_vals.append(baseline.shifted[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline.shifted + residual_vec
    return predicted_expr, predicted_expr - baseline.control
