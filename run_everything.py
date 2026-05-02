#!/usr/bin/env python3
"""
D3 orchestrator — standalone.

Imports from analysis/, extraction/, data/, utils/ directly. No subprocess
calls to scripts/*.py. All bug-fixed logic lives in this file, so nothing
in scripts/ needs patching.

Per model × initialization the model is loaded ONCE and kept in memory while
all analyses run against it.

Output goes to outputs/{hidden_states,results,figures,logs}<suffix>/ so the
old bug-era results are never touched.

Usage:
    python run_everything.py                            # all analyses, all models
    python run_everything.py --only main                # phase 2/1/3/4 only
    python run_everything.py --only main,causal         # + causal (sweep+steering)
    python run_everything.py --only main,causal,mlp,leace
    python run_everything.py --models llama31_8b        # one model
    python run_everything.py --trained-only             # skip random baseline
    python run_everything.py --only causal --force      # redo causal
    python run_everything.py --suffix _v2               # different output root

Analyses (--only, comma-separated):
    main      extract hidden states → Phase 2 → 1 → 3 → 4
    causal    Exp 1 (ablation sweep) + Exp 5 (steering)  [needs main]
    mlp       MLP neuron localization + ablation sweep
    leace     LEACE concept erasure
    plots     figures per model and aggregate
"""

import os
import sys
import json
import gc
import argparse
import shutil
import time
import itertools
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# Model catalog
# ============================================================

MODELS = {
    # tag : (hf_name, has_random_baseline)
    "llama32_1b":          ("meta-llama/Llama-3.2-1B",          True),
    "llama31_8b":          ("meta-llama/Llama-3.1-8B",          True),
    "llama31_8b_instruct": ("meta-llama/Llama-3.1-8B-Instruct", False),
    "qwen25_7b":           ("Qwen/Qwen2.5-7B",                  True),
}

DOMAINS = ["language", "reasoning", "emotion", "tom"]
ALL_ANALYSES = ["main", "causal", "mlp", "leace", "plots"]

_LOG_FH = None


def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    if _LOG_FH:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def cleanup_hf_cache():
    """Remove HF model weights from cache. Between runs this is essential on
    disk-constrained boxes (runpod) — full set of 4 models is ~60-80GB."""
    import glob
    home = os.path.expanduser("~")
    patterns = [
        f"{home}/.cache/huggingface/hub/models--*",
        "/root/.cache/huggingface/hub/models--*",
    ]
    total_freed = 0
    for pat in patterns:
        for path in glob.glob(pat):
            try:
                # size before removing
                sz = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
                shutil.rmtree(path, ignore_errors=True)
                total_freed += sz
            except Exception as e:
                log(f"  cache cleanup skip {path}: {e}")
    # also datasets cache if it's huge
    try:
        import subprocess as sp
        out = sp.check_output(["df", "-h", "/"], text=True).strip().split("\n")[-1]
        log(f"  freed ~{total_freed/1e9:.1f} GB; disk: {out}")
    except Exception:
        log(f"  freed ~{total_freed/1e9:.1f} GB")


def banner(title: str, char: str = "=", w: int = 72):
    log(char * w); log(f"  {title}"); log(char * w)


# ============================================================
# Paths
# ============================================================

def run_tag(tag: str, rnd: bool) -> str:
    return f"{MODELS[tag][0].split('/')[-1]}_n500" + ("_random" if rnd else "")

def hs_dir(tag, rnd, suffix):
    return PROJECT_ROOT / f"outputs/hidden_states{suffix}" / run_tag(tag, rnd)

def res_dir(tag, rnd, suffix):
    return PROJECT_ROOT / f"outputs/results{suffix}" / run_tag(tag, rnd)

def fig_dir(tag, rnd, suffix):
    return PROJECT_ROOT / f"outputs/figures{suffix}" / run_tag(tag, rnd)

def log_dir(suffix):
    return PROJECT_ROOT / f"outputs/logs{suffix}"


def config_for(tag: str) -> dict:
    """Reuse existing configs/models/<tag>.yaml for prompts/paths."""
    import yaml
    p = PROJECT_ROOT / "configs" / "models" / f"{tag}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    return yaml.safe_load(p.read_text())


# ============================================================
# JSON helpers
# ============================================================

def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, tuple): return list(o)
        return o

    def walk(x):
        if isinstance(x, dict): return {str(k): walk(v) for k, v in x.items()}
        if isinstance(x, list): return [walk(v) for v in x]
        return conv(x)

    with open(path, "w") as f:
        json.dump(walk(data), f, indent=2)


# ============================================================
# The bug fix: top-k by |t| everywhere
# ============================================================

def select_top_k_abs(t_values: np.ndarray, top_k_percent: float = 1.0) -> np.ndarray:
    """Boolean mask selecting top-k% dims by |t|. This is THE fix."""
    abs_t = np.abs(np.nan_to_num(t_values, nan=0.0, posinf=0.0, neginf=0.0))
    threshold = np.percentile(abs_t, 100 - top_k_percent)
    return abs_t >= threshold


def ensure_phase2_fixed_installed(phase2_src: Optional[Path]):
    """The analysis/phase2_localization.py module needs the fix because
    phase1_geometry.py's run_restricted_geometry doesn't, but run_phase2
    imported here DOES need |t| selection.

    Since run_phase2 is implemented in this orchestrator (see run_phase2_inline),
    we don't strictly need to patch analysis/phase2_localization.py. We only
    patch it if a fixed source is provided, for safety/consistency.
    """
    dst = PROJECT_ROOT / "analysis" / "phase2_localization.py"
    if not dst.exists():
        log("  analysis/phase2_localization.py missing — skipping install")
        return
    text = dst.read_text()
    if "neuron_sets_signed" in text or "[FIX-ABS-T" in text:
        log("  analysis/phase2_localization.py already fixed")
        return
    if phase2_src and phase2_src.exists():
        bak = dst.with_suffix(dst.suffix + ".orig")
        if not bak.exists():
            shutil.copy2(dst, bak)
        shutil.copy2(phase2_src, dst)
        log(f"  installed fixed phase2 → {dst}")
    else:
        log(f"  note: phase2 not fixed in analysis/, but orchestrator uses "
            f"its own abs-t selection so main analysis is unaffected")


# ============================================================
# Model / extraction / loading
# ============================================================

def load_model(hf_name: str, random_init: bool, dtype: str = "float16"):
    from extraction.hidden_states import load_model_and_tokenizer
    return load_model_and_tokenizer(hf_name, dtype=dtype, random_init=random_init)


def extract_all(model, tokenizer, config: dict, out_dir: Path, force: bool):
    """Extract localizer + analysis hidden states, save to disk. Skip if present."""
    from data.loaders import load_all_localizer_data, load_all_analysis_data
    from extraction.hidden_states import extract_and_save

    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = config["model"]["batch_size"]
    max_len    = config["model"]["max_seq_length"]

    # What files should exist after a complete extraction?
    expected = []
    for cat in DOMAINS:
        expected += [f"{cat}_target_hidden_states.npy",
                     f"{cat}_control_hidden_states.npy",
                     f"{cat}_hidden_states.npy"]
    if not force and all((out_dir / f).exists() for f in expected):
        log(f"  extract: skip (all hidden states already present in {out_dir})")
        return

    # Localizer
    log("  loading localizer data")
    loc = load_all_localizer_data(config, debug=False)
    for cat, (target, control) in loc.items():
        for suffix_name, samples in [("target", target), ("control", control)]:
            key = f"{cat}_{suffix_name}"
            npy = out_dir / f"{key}_hidden_states.npy"
            if not force and npy.exists():
                log(f"    skip {key}: exists")
                continue
            log(f"    extracting {key} (n={len(samples)})")
            extract_and_save(model, tokenizer, samples, str(out_dir), key,
                             batch_size=batch_size, max_seq_length=max_len)

    # Analysis
    log("  loading analysis data")
    ana = load_all_analysis_data(config, debug=False)
    for cat, samples in ana.items():
        npy = out_dir / f"{cat}_hidden_states.npy"
        if not force and npy.exists():
            log(f"    skip {cat}: exists")
            continue
        log(f"    extracting {cat} (n={len(samples)})")
        extract_and_save(model, tokenizer, samples, str(out_dir), cat,
                         batch_size=batch_size, max_seq_length=max_len)


def load_hs(out_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load saved hidden states. Returns (localizer_hs, analysis_hs)."""
    localizer_hs, analysis_hs = {}, {}
    for cat in DOMAINS:
        for suf in ["target", "control"]:
            p = out_dir / f"{cat}_{suf}_hidden_states.npy"
            if p.exists():
                localizer_hs[f"{cat}_{suf}"] = np.load(p)
        p = out_dir / f"{cat}_hidden_states.npy"
        if p.exists():
            analysis_hs[cat] = np.load(p)
    return localizer_hs, analysis_hs


# ============================================================
# Analysis: main (Phase 2 → Phase 1 → Phase 3 → Phase 4)
# Uses |t| selection — the bug fix — inline here.
# ============================================================

def run_phase2_inline(localizer_hs: Dict[str, np.ndarray],
                     analysis_layer: int = -1,
                     top_k_percent: float = 1.0) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Phase 2 with |t| selection. Returns (results, masks)."""
    from scipy.stats import ttest_ind
    from itertools import combinations

    banner("Phase 2: Contrast-Based Localization (|t|)")

    results = {"top_k_percent": top_k_percent, "analysis_layer": analysis_layer}
    masks = {}
    masks_signed = {}
    t_values_all = {}

    log(f"  selection rule: top {top_k_percent}% by |t|")
    for cat in DOMAINS:
        t_key = f"{cat}_target"; c_key = f"{cat}_control"
        if t_key not in localizer_hs or c_key not in localizer_hs:
            log(f"  [SKIP] {cat}: missing localizer"); continue

        T = localizer_hs[t_key][:, analysis_layer, :].astype(np.float64)
        C = localizer_hs[c_key][:, analysis_layer, :].astype(np.float64)
        D = T.shape[1]
        t_vals, _ = ttest_ind(T, C, axis=0, equal_var=False)
        t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
        t_values_all[cat] = t_vals

        mask_abs    = select_top_k_abs(t_vals, top_k_percent)
        # signed version for legacy comparison
        abs_t = np.abs(t_vals)
        thr_signed = np.percentile(t_vals, 100 - top_k_percent)
        mask_signed = t_vals >= thr_signed

        masks[cat] = mask_abs
        masks_signed[cat] = mask_signed

        n_abs    = int(mask_abs.sum())
        n_neg_in = int((t_vals[mask_abs] < 0).sum())
        iou_vs_signed = float((mask_abs & mask_signed).sum() /
                              max((mask_abs | mask_signed).sum(), 1))

        log(f"  {cat}: n={n_abs}  mean|t|={abs_t[mask_abs].mean():.3f}  "
            f"max|t|={abs_t.max():.3f}  n_negative_in_abs={n_neg_in}  "
            f"IoU(abs,signed)={iou_vs_signed:.3f}")

        results[f"{cat}_n_selected"]             = n_abs
        results[f"{cat}_mean_abs_t"]             = float(abs_t[mask_abs].mean())
        results[f"{cat}_max_abs_t"]              = float(abs_t.max())
        results[f"{cat}_n_negative_in_abs_set"]  = n_neg_in
        results[f"{cat}_iou_abs_vs_signed"]      = iou_vs_signed

    # pairwise IoU
    available = [c for c in DOMAINS if c in masks]
    log("\n  --- Pairwise Overlap (IoU, abs-based) ---")
    overlap = {}
    for i, j in combinations(available, 2):
        inter = int((masks[i] & masks[j]).sum())
        union = int((masks[i] | masks[j]).sum())
        iou = inter / union if union else 0.0
        overlap[f"{i}_vs_{j}"] = iou
        log(f"    {i} vs {j}: IoU = {iou:.4f}")
    results["pairwise_overlap_iou"] = overlap

    # dim sharing
    if len(available) == 4:
        all_masks = np.stack([masks[c] for c in available], axis=0)
        n_in = all_masks.sum(axis=0)
        for k in range(5):
            cnt = int((n_in == k).sum())
            if cnt:
                results[f"dims_in_{k}_networks"] = cnt
                log(f"    in {k} networks: {cnt} dims")

    results["neuron_sets"]        = {c: [int(d) for d in np.where(masks[c])[0]] for c in available}
    results["neuron_sets_signed"] = {c: [int(d) for d in np.where(masks_signed[c])[0]] for c in available}
    results["t_values"]           = {c: t_values_all[c].tolist() for c in available}
    return results, masks


def run_phase2_per_layer_inline(localizer_hs, top_k_percent: float = 1.0) -> dict:
    from scipy.stats import ttest_ind
    log("\n  --- Per-Layer Localization ---")
    first_key = [k for k in localizer_hs if k.endswith("_target")][0]
    n_layers = localizer_hs[first_key].shape[1]
    out = {}
    for cat in DOMAINS:
        t_key = f"{cat}_target"; c_key = f"{cat}_control"
        if t_key not in localizer_hs: continue
        stats = []
        for L in range(n_layers):
            T = localizer_hs[t_key][:, L, :].astype(np.float64)
            C = localizer_hs[c_key][:, L, :].astype(np.float64)
            D = T.shape[1]
            t_vals, _ = ttest_ind(T, C, axis=0, equal_var=False)
            t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
            abs_t = np.abs(t_vals)
            mask = select_top_k_abs(t_vals, top_k_percent)
            stats.append({
                "layer": L,
                "n_selected": int(mask.sum()),
                "mean_t": float(abs_t[mask].mean()) if mask.sum() else 0.0,
                "mean_abs_t": float(abs_t[mask].mean()) if mask.sum() else 0.0,
                "mean_signed_t": float(t_vals[mask].mean()) if mask.sum() else 0.0,
                "max_t": float(abs_t.max()),
                "max_abs_t": float(abs_t.max()),
            })
        peak = max(stats, key=lambda x: x["mean_abs_t"])
        out[cat] = {"per_layer": stats, "peak_layer": peak["layer"], "peak_mean_t": peak["mean_abs_t"]}
        log(f"    {cat}: peak L{peak['layer']} mean|t|={peak['mean_abs_t']:.3f}")
    return out


def do_main(tag, rnd, state, args):
    """Run Phase 2 → 1 → 3 → 4. `state` carries localizer_hs / analysis_hs."""
    rd = res_dir(tag, rnd, args.suffix)
    rd.mkdir(parents=True, exist_ok=True)

    required = ["phase2_localization.json", "phase1_geometry.json",
                "phase3_connectivity.json", "phase4_topology.json"]
    if not args.force and all((rd / f).exists() for f in required):
        log("  main: skip (all phases done)")
        return 0

    localizer_hs = state["localizer_hs"]
    analysis_hs  = state["analysis_hs"]
    analysis_layer = -1

    # Phase 2
    p2, masks = run_phase2_inline(localizer_hs, analysis_layer=analysis_layer, top_k_percent=1.0)
    p2["per_layer"] = run_phase2_per_layer_inline(localizer_hs, top_k_percent=1.0)
    save_json(p2, rd / "phase2_localization.json")
    state["neuron_sets"] = p2["neuron_sets"]

    # Phase 1
    banner("Phase 1: Representation Geometry")
    from analysis.phase1_geometry import (
        compute_all_compactness, compute_pairwise_cka, evaluate_brain_predictions_cka,
        compute_layer_evolution, compute_tsne, run_restricted_geometry,
    )
    p1 = {}
    log("  compactness")
    p1["compactness"] = compute_all_compactness(analysis_hs, layer=analysis_layer)
    for c, v in p1["compactness"].items():
        log(f"    {c}: {v:.4f}" if isinstance(v, float)
            else f"    {c}: {v.get('mean', v):.4f}")

    log("  pairwise CKA")
    cka = compute_pairwise_cka(analysis_hs, layer=analysis_layer)
    p1["pairwise_cka"] = {str(k): v for k, v in cka.items()}
    for pair, v in cka.items():
        log(f"    {pair[0]} vs {pair[1]}: {v:.4f}")

    brain = evaluate_brain_predictions_cka(cka)
    p1["brain_predictions_cka"] = brain
    matches = sum(1 for v in brain.values() if v.get("match"))
    log(f"  brain predictions: {matches}/{len(brain)} matched")

    log("  CKA layer evolution")
    try:
        evo = compute_layer_evolution(analysis_hs, method="cka")
        p1["layer_evolution_cka"] = {str(k): (v.tolist() if hasattr(v, "tolist") else v)
                                      for k, v in evo.items()}
    except Exception as e:
        log(f"    WARN: layer evolution failed: {e}")

    log("  t-SNE")
    try:
        coords, labels, cats = compute_tsne(analysis_hs, layer=analysis_layer)
        p1["tsne"] = {"coords": coords.tolist(), "labels": labels.tolist()}
    except Exception as e:
        log(f"    WARN: t-SNE failed: {e}")

    log("  restricted geometry (using phase2 neuron_sets)")
    try:
        rest = run_restricted_geometry(analysis_hs, p2["neuron_sets"], analysis_layer=analysis_layer)
        p1["restricted"] = rest
    except Exception as e:
        log(f"    WARN: restricted geometry failed: {e}")

    save_json(p1, rd / "phase1_geometry.json")

    # Phase 3
    banner("Phase 3: Functional Connectivity")
    from analysis.phase3_connectivity import run_phase3
    p3 = run_phase3(analysis_hs, neuron_sets=p2["neuron_sets"],
                    analysis_layer=analysis_layer, normalize="zscore")
    W = p3.pop("connectivity_matrix")
    np.save(rd / "connectivity_matrix.npy", W)
    save_json(p3, rd / "phase3_connectivity.json")
    state["connectivity_matrix"] = W
    state["neuron_labels"] = p3["neuron_labels"]

    # Phase 4
    banner("Phase 4: Network Topology")
    from analysis.phase4_topology import run_phase4
    p4 = run_phase4(W, [tuple(x) if isinstance(x, list) else x for x in p3["neuron_labels"]],
                    brain_prediction_result=brain,
                    threshold_percentile=95, n_random_graphs=100)
    save_json(p4, rd / "phase4_topology.json")

    log(f"  main: done — {rd}")
    return 0


# ============================================================
# Analysis: causal Exp 1 (ablation sweep) + Exp 5 (steering)
# Both use |t|-based selection (the bug fix) on residual stream dims.
# ============================================================

def _get_tf_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return None


def _compute_loss(model, tokenizer, texts: List[str], max_length=512) -> float:
    import torch
    total_loss, n_tok = 0.0, 0
    device = next(model.parameters()).device
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_length).to(device)
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
            sl = inputs["input_ids"].shape[1]
            total_loss += out.loss.item() * sl
            n_tok += sl
    return total_loss / n_tok if n_tok else 0.0


def _eval_texts_for_domain(eval_data, domain, max_n):
    texts = eval_data.get(domain, {}).get("texts", [])
    if not texts:
        items = eval_data.get(domain, {}).get("items", [])
        texts = [it["prompt"] for it in items] if items else []
    return texts[:max_n]


def _load_eval_data(config: dict, max_per_domain: int = 200) -> dict:
    """Same interface as scripts/causal_validation.py's load_evaluation_data,
    but duplicated here so we don't import from scripts/."""
    from datasets import load_dataset
    import random, glob, csv
    random.seed(42)

    eval_data = {}
    prompts_cfg = config["prompts"]

    # Language
    stimuli_dir = config["data"]["language"].get(
        "alkhamissi_stimuli_path", "data/stimuli/language/")
    texts = []
    for csv_path in sorted(glob.glob(os.path.join(stimuli_dir, "langloc_fmri_*.csv"))):
        with open(csv_path) as f:
            r = csv.reader(f); next(r)
            for row in r:
                if row[-1].strip() == "S":
                    words = [w.strip().lower() for w in row[1:-1]]
                    texts.append(prompts_cfg["language"].format(text=" ".join(words)))
    eval_data["language"] = {"texts": texts[:max_per_domain]}

    # Reasoning
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = []
        for ex in ds:
            ch = ex["choices"]
            labels, tx = ch["label"], ch["text"]
            if len(labels) < 2: continue
            cs = "  ".join(f"{l}) {t}" for l, t in zip(labels, tx))
            items.append({"prompt": f"Answer the following question.\n"
                                    f"Question: {ex['question']}\n{cs}\nYour answer is:"})
        random.shuffle(items)
        eval_data["reasoning"] = {"items": items[:max_per_domain]}
    except Exception as e:
        log(f"    reasoning eval SKIP: {e}"); eval_data["reasoning"] = {"items": []}

    # Emotion
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
        texts = []
        for ex in ds:
            if len(ex["labels"]) == 1 and ex["labels"][0] != 27:
                texts.append(prompts_cfg["emotion"].format(text=ex["text"]))
        random.shuffle(texts)
        eval_data["emotion"] = {"texts": texts[:max_per_domain]}
    except Exception as e:
        log(f"    emotion eval SKIP: {e}"); eval_data["emotion"] = {"texts": []}

    # ToM
    try:
        ds = load_dataset("facebook/ExploreToM", split="train")
        items = []
        for ex in ds:
            story = ex.get("infilled_story", ex.get("story", ""))
            q = ex.get("question", "")
            if story and q:
                items.append({"prompt": f"{story}\nQuestion: {q}\nAnswer:"})
        random.shuffle(items)
        eval_data["tom"] = {"items": items[:max_per_domain],
                            "texts": [it["prompt"] for it in items[:max_per_domain]]}
    except Exception as e:
        log(f"    tom eval SKIP: {e}"); eval_data["tom"] = {"items": [], "texts": []}

    return eval_data


class AblationHook:
    """Forward-hook-based mean ablation on selected residual-stream dims."""
    def __init__(self, model, dims: List[int]):
        import torch
        self.model = model
        self.dims = torch.tensor(dims, dtype=torch.long)
        self.handles = []
        self.mean_values = {}

    def compute_means(self, analysis_hs: Dict[str, np.ndarray]):
        import torch
        allH = np.concatenate(list(analysis_hs.values()), axis=0)
        n_layers = allH.shape[1]
        for L in range(n_layers):
            m = allH[:, L, :].mean(axis=0)
            self.mean_values[L] = torch.tensor(m[self.dims.numpy()], dtype=torch.float16)

    def attach(self):
        import torch
        self.detach()
        tf = _get_tf_layers(self.model)
        for L, mv in self.mean_values.items():
            def mk(Li, meanv):
                def hk(module, inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    d = self.dims.to(hs.device)
                    hs = hs.clone()
                    hs[:, :, d] = meanv.to(hs.device).to(hs.dtype)
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return hk
            self.handles.append(tf[L].register_forward_hook(mk(L, mv)))

    def detach(self):
        for h in self.handles: h.remove()
        self.handles = []


def do_causal(tag, rnd, state, args):
    """Exp 1: ablation sweep (specific vs random vs anti-selective) at top-layer
    Exp 5: steering (add α·(target-control) to selected dims at every layer).

    Both use |t|-based selection."""
    import torch
    rd = res_dir(tag, rnd, args.suffix); rd.mkdir(parents=True, exist_ok=True)
    cv_dir = rd / "causal_validation"; cv_dir.mkdir(exist_ok=True)

    exp1_path = cv_dir / "exp1_sweep.json"
    exp5_path = cv_dir / "exp5_steering.json"
    if not args.force and exp1_path.exists() and exp5_path.exists():
        log("  causal: skip (exp1 + exp5 done)"); return 0

    model = state["model"]; tokenizer = state["tokenizer"]
    localizer_hs = state["localizer_hs"]; analysis_hs = state["analysis_hs"]

    if state.get("eval_data") is None:
        log("  loading evaluation data")
        state["eval_data"] = _load_eval_data(state["config"],
                                              max_per_domain=args.max_eval_samples)
    eval_data = state["eval_data"]

    D = list(analysis_hs.values())[0].shape[2]

    # Rank dims per ablate_domain by |t| at last layer (residual stream basis)
    from scipy.stats import ttest_ind
    rng = np.random.RandomState(42)

    # baseline losses
    log("  baseline losses")
    baseline = {}
    for dm in DOMAINS:
        texts = _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)
        baseline[dm] = {"loss": _compute_loss(model, tokenizer, texts)} if texts else {"loss": None}
        log(f"    {dm}: {baseline[dm]['loss']}")

    # ==== Exp 1: sweep ====
    if args.force or not exp1_path.exists():
        banner("Causal Exp 1: ablation sweep (|t|-ranked)")
        k_values = [v for v in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] if v < D // 2]
        exp1 = {}

        for ablate in DOMAINS:
            t_key = f"{ablate}_target"; c_key = f"{ablate}_control"
            if t_key not in localizer_hs: continue

            T = localizer_hs[t_key][:, -1, :].astype(np.float64)
            C = localizer_hs[c_key][:, -1, :].astype(np.float64)
            t_vals, _ = ttest_ind(T, C, axis=0, equal_var=False)
            t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
            abs_t = np.abs(t_vals)
            # rank by |t|
            sorted_desc = np.argsort(abs_t)[::-1]  # most-selective first
            sorted_asc  = np.argsort(abs_t)         # least-selective first (anti)

            exp1[ablate] = {"baseline": baseline, "k_values": k_values}
            log(f"\n  -- ablate {ablate} --")
            for k in k_values:
                row = {"k": k}
                # specific
                hk = AblationHook(model, sorted_desc[:k].tolist())
                hk.compute_means(analysis_hs); hk.attach()
                row["domain_specific"] = {dm: {"loss": _compute_loss(
                    model, tokenizer, _eval_texts_for_domain(eval_data, dm, args.max_eval_samples))}
                    for dm in DOMAINS if _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)}
                hk.detach()

                # anti-selective
                hk = AblationHook(model, sorted_asc[:k].tolist())
                hk.compute_means(analysis_hs); hk.attach()
                row["anti_selective"] = {dm: {"loss": _compute_loss(
                    model, tokenizer, _eval_texts_for_domain(eval_data, dm, args.max_eval_samples))}
                    for dm in DOMAINS if _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)}
                hk.detach()

                # random
                rand_runs = []
                for r in range(args.n_random):
                    dims = rng.choice(D, k, replace=False).tolist()
                    hk = AblationHook(model, dims)
                    hk.compute_means(analysis_hs); hk.attach()
                    rand_runs.append({dm: {"loss": _compute_loss(
                        model, tokenizer, _eval_texts_for_domain(eval_data, dm, args.max_eval_samples))}
                        for dm in DOMAINS if _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)})
                    hk.detach()
                row["random_runs"] = rand_runs
                exp1[ablate].setdefault("sweep", {})[str(k)] = row
                log(f"    k={k}: specific={row['domain_specific'].get(ablate, {}).get('loss'):.4f}"
                    if row['domain_specific'].get(ablate) else f"    k={k}: done")

        save_json(exp1, exp1_path)

    # ==== Exp 5: steering ====
    if args.force or not exp5_path.exists():
        banner("Causal Exp 5: representation steering (|t|-ranked)")
        alphas = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        n_layers = list(localizer_hs.values())[0].shape[1]
        tf = _get_tf_layers(model)
        # use neuron_sets from Phase 2 (abs-based already)
        neuron_sets = state.get("neuron_sets")
        if neuron_sets is None:
            # rebuild from phase2_localization.json if main already ran
            p = rd / "phase2_localization.json"
            if p.exists():
                neuron_sets = json.loads(p.read_text())["neuron_sets"]
        if neuron_sets is None:
            log("  [ABORT] Exp 5 needs neuron_sets from Phase 2 — run --only main first")
            return 2
        exp5 = {}
        for steer in DOMAINS:
            if steer not in neuron_sets: continue
            t_key = f"{steer}_target"; c_key = f"{steer}_control"
            if t_key not in localizer_hs: continue
            dims = neuron_sets[steer]
            dims_t = torch.tensor(dims, dtype=torch.long)
            # steering vectors per layer (only on selected dims)
            sv = {}
            for L in range(n_layers):
                tm = localizer_hs[t_key][:, L, :].mean(0)
                cm = localizer_hs[c_key][:, L, :].mean(0)
                diff = tm - cm
                sv[L] = torch.tensor(diff[dims], dtype=torch.float16)

            log(f"\n  -- steer {steer} (|dims|={len(dims)}) --")
            exp5[steer] = {}
            for a in alphas:
                hs_handles = []
                for L in range(n_layers):
                    def mk(Li, svec, alpha, didx):
                        def hk(module, inp, out):
                            hs = out[0] if isinstance(out, tuple) else out
                            d = didx.to(hs.device)
                            steer_vec = svec.to(hs.device) * alpha
                            hs = hs.clone()
                            hs[:, :, d] = hs[:, :, d] + steer_vec.unsqueeze(0).unsqueeze(0)
                            return (hs,) + out[1:] if isinstance(out, tuple) else hs
                        return hk
                    hs_handles.append(tf[L].register_forward_hook(mk(L, sv[L], a, dims_t)))

                effects = {}
                for dm in DOMAINS:
                    texts = _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)
                    if texts:
                        effects[dm] = {"loss": _compute_loss(model, tokenizer, texts)}
                for h in hs_handles: h.remove()
                exp5[steer][f"{a:+.1f}"] = effects
                log(f"    α={a:+.1f}: self_loss={effects.get(steer, {}).get('loss')}")
        save_json(exp5, exp5_path)

    log(f"  causal: done — {cv_dir}")
    return 0


# ============================================================
# Analysis: MLP causal (localization + sweep on MLP neurons)
# Uses |t| on MLP intermediate activations (post-gate).
# ============================================================

def do_mlp(tag, rnd, state, args):
    """Extract MLP intermediate activations, rank by |t|, ablate top-k at peak layer,
    evaluate all 4 domains."""
    import torch
    rd = res_dir(tag, rnd, args.suffix); rd.mkdir(parents=True, exist_ok=True)
    mlp_dir = rd / "causal_v4"; mlp_dir.mkdir(exist_ok=True)
    loc_path = mlp_dir / "localization.json"
    sw_path  = mlp_dir / "ablation_sweep.json"
    if not args.force and loc_path.exists() and sw_path.exists():
        log("  mlp: skip (localization + sweep done)"); return 0

    model = state["model"]; tokenizer = state["tokenizer"]
    config = state["config"]
    batch_size = config["model"]["batch_size"]
    max_len    = config["model"]["max_seq_length"]

    if state.get("eval_data") is None:
        state["eval_data"] = _load_eval_data(config, max_per_domain=args.max_eval_samples)
    eval_data = state["eval_data"]

    # Get localizer texts
    from data.loaders import load_all_localizer_data
    loc = load_all_localizer_data(config, debug=False)

    # Extract MLP intermediate activations (post-gate, pre-down_proj input)
    # via forward_pre_hook on down_proj.
    inter_size = model.config.intermediate_size
    n_layers   = model.config.num_hidden_layers
    device = next(model.parameters()).device

    def extract_inter(texts: List[str]) -> Dict[int, np.ndarray]:
        """Returns {layer: (N, inter_size)} of last-token MLP intermediate activations.

        Per-batch lifecycle:
          1. Install forward_pre_hook on each layer's mlp.down_proj
          2. Run batch; hook stores (B, S, inter_size) tensor
          3. Extract last-token (B, inter_size), append per-item numpy vectors
          4. Detach hooks, clear buffers, next batch
        """
        per_layer: Dict[int, List[np.ndarray]] = {L: [] for L in range(n_layers)}
        n_batches = (len(texts) + batch_size - 1) // batch_size
        for bi in range(n_batches):
            s, e = bi * batch_size, min((bi + 1) * batch_size, len(texts))
            batch = texts[s:e]

            buf: Dict[int, torch.Tensor] = {}
            handles = []
            for L in range(n_layers):
                def mk(Li):
                    def hk(module, inp):
                        buf[Li] = inp[0].detach().cpu()  # (B, S, inter_size)
                    return hk
                handles.append(
                    model.model.layers[L].mlp.down_proj.register_forward_pre_hook(mk(L)))

            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True, max_length=max_len).to(device)
            seq_lengths = inputs["attention_mask"].sum(dim=1) - 1

            with torch.no_grad():
                model(**inputs)

            for h in handles: h.remove()

            # last-token extraction
            for L in range(n_layers):
                t = buf[L]  # (B, S, inter_size)
                for i in range(t.shape[0]):
                    last_pos = int(seq_lengths[i].item())
                    per_layer[L].append(t[i, last_pos, :].numpy())
            del buf
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        return {L: np.stack(per_layer[L], axis=0) for L in range(n_layers)}

    # Localize per domain
    banner("MLP causal: localization (per-layer, |t|)")
    from scipy.stats import ttest_ind
    localization = {}   # {cat: {peak_layer, peak_mean_abs_t, per_layer: {L: {...}}}}
    # For sweep we only need the peak-layer selected neurons per cat
    peak_selected = {}
    for cat in DOMAINS:
        if cat not in loc: continue
        target, control = loc[cat]
        t_texts = [s["text"] for s in target]
        c_texts = [s["text"] for s in control]
        log(f"  localizing {cat}: {len(t_texts)} target + {len(c_texts)} control")

        t_inter = extract_inter(t_texts)
        c_inter = extract_inter(c_texts)

        per_layer = {}
        for L in range(n_layers):
            T = t_inter[L].astype(np.float64)
            C = c_inter[L].astype(np.float64)
            D = T.shape[1]
            t_vals, _ = ttest_ind(T, C, axis=0, equal_var=False)
            t_vals = np.nan_to_num(t_vals, nan=0.0, posinf=0.0, neginf=0.0)
            abs_t = np.abs(t_vals)
            mask = select_top_k_abs(t_vals, 1.0)
            sel = np.where(mask)[0].tolist()
            per_layer[L] = {
                "n_selected": int(mask.sum()),
                "mean_abs_t": float(abs_t[mask].mean()) if mask.sum() else 0.0,
                "max_abs_t": float(abs_t.max()),
                "selected_neurons": sel,
            }
        peak_L = max(per_layer, key=lambda L: per_layer[L]["mean_abs_t"])
        localization[cat] = {
            "peak_layer": int(peak_L),
            "peak_mean_abs_t": per_layer[peak_L]["mean_abs_t"],
            "per_layer": {str(L): {k: v for k, v in d.items() if k != "selected_neurons"}
                          for L, d in per_layer.items()},
        }
        peak_selected[cat] = {"layer": int(peak_L), "neurons": per_layer[peak_L]["selected_neurons"]}
        log(f"    {cat}: peak L{peak_L}  mean|t|={per_layer[peak_L]['mean_abs_t']:.3f}  "
            f"n={per_layer[peak_L]['n_selected']}")
        del t_inter, c_inter; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    save_json({"localization": localization, "peak_selected": peak_selected}, loc_path)

    # Sweep
    banner("MLP causal: ablation sweep at peak layer")

    class MLPAblHook:
        def __init__(self, model): self.model = model; self.handles = []
        def attach(self, amap: Dict[int, List[int]]):
            import torch
            self.detach()
            for L, neurons in amap.items():
                if not neurons: continue
                idx = torch.tensor(neurons, dtype=torch.long)
                def mk(ii):
                    def hk(module, inp):
                        x = inp[0]; x = x.clone()
                        x[:, :, ii.to(x.device)] = 0.0
                        return (x,) + inp[1:]
                    return hk
                self.handles.append(
                    model.model.layers[L].mlp.down_proj.register_forward_pre_hook(mk(idx)))
        def detach(self):
            for h in self.handles: h.remove()
            self.handles = []

    k_values_full = [v for v in [1, 5, 10, 20, 50, 100, 200, 500] if v < inter_size // 2]
    rng = np.random.RandomState(42)
    sweep = {"baseline": {}, "k_values": k_values_full}

    # baseline
    for dm in DOMAINS:
        texts = _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)
        sweep["baseline"][dm] = {"loss": _compute_loss(model, tokenizer, texts)} if texts else None

    for ablate in DOMAINS:
        if ablate not in peak_selected: continue
        L = peak_selected[ablate]["layer"]
        sel = peak_selected[ablate]["neurons"]
        # [FIX-MLP-KCAP] per-domain k must not exceed len(sel); otherwise multiple
        # k values collapse to the same "ablate everything selected" result.
        k_values = [v for v in k_values_full if v <= len(sel)]
        log(f"\n  -- ablate {ablate} at L{L} (|sel|={len(sel)}) --  k={k_values}")
        sweep[ablate] = {"peak_layer": L}
        for k in k_values:
            row = {"k": k}
            # specific
            hk = MLPAblHook(model)
            hk.attach({L: sel[:k] if k <= len(sel) else sel})
            row["specific"] = {dm: {"loss": _compute_loss(
                model, tokenizer, _eval_texts_for_domain(eval_data, dm, args.max_eval_samples))}
                for dm in DOMAINS if _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)}
            hk.detach()
            # random
            rand_runs = []
            for r in range(args.n_random):
                dims = rng.choice(inter_size, k, replace=False).tolist()
                hk = MLPAblHook(model); hk.attach({L: dims})
                rand_runs.append({dm: {"loss": _compute_loss(
                    model, tokenizer, _eval_texts_for_domain(eval_data, dm, args.max_eval_samples))}
                    for dm in DOMAINS if _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)})
                hk.detach()
            row["random_runs"] = rand_runs
            sweep[ablate].setdefault("sweep", {})[str(k)] = row
            log(f"    k={k}: self_specific_loss={row['specific'].get(ablate, {}).get('loss')}")

    save_json(sweep, sw_path)
    log(f"  mlp: done — {mlp_dir}")
    return 0


# ============================================================
# Analysis: LEACE (concept erasure)
# Not affected by the bug, but rerun for consistency.
# ============================================================

def do_leace(tag, rnd, state, args):
    """Compute rank-1 mean-diff direction per domain × layer, project it out
    at every layer, evaluate loss on all domains."""
    import torch
    rd = res_dir(tag, rnd, args.suffix); rd.mkdir(parents=True, exist_ok=True)
    out_dir = rd / "causal_leace_mean_diff"; out_dir.mkdir(exist_ok=True)
    all_path = out_dir / "all_layer_erasure.json"
    if not args.force and all_path.exists():
        log("  leace: skip (all_layer_erasure.json exists)"); return 0

    model = state["model"]; tokenizer = state["tokenizer"]
    localizer_hs = state["localizer_hs"]

    if state.get("eval_data") is None:
        state["eval_data"] = _load_eval_data(state["config"],
                                              max_per_domain=args.max_eval_samples)
    eval_data = state["eval_data"]

    banner("LEACE: rank-1 mean-diff erasure (all layers)")

    directions = {}
    for cat in DOMAINS:
        t_key = f"{cat}_target"; c_key = f"{cat}_control"
        if t_key not in localizer_hs: continue
        T = localizer_hs[t_key]; C = localizer_hs[c_key]
        n_layers = T.shape[1]
        cat_d = {}
        for L in range(n_layers):
            d = T[:, L, :].mean(0) - C[:, L, :].mean(0)
            n = np.linalg.norm(d)
            cat_d[L] = (d / n) if n > 1e-10 else np.zeros_like(d)
        directions[cat] = cat_d
        log(f"  {cat}: directions for {len(cat_d)} layers")

    # baseline
    log("  baseline losses")
    baseline = {}
    for dm in DOMAINS:
        texts = _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)
        baseline[dm] = _compute_loss(model, tokenizer, texts) if texts else None
        log(f"    {dm}: {baseline[dm]}")

    tf = _get_tf_layers(model)

    results = {"baseline": baseline}
    for erase in DOMAINS:
        if erase not in directions: continue
        log(f"\n  -- erase {erase} direction at all layers --")
        cd = directions[erase]
        handles = []
        for L, d in cd.items():
            if np.linalg.norm(d) < 1e-10: continue
            dt = torch.tensor(d, dtype=torch.float32)
            def mk(dd):
                def hk(module, inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    dv = dd.to(hs.device)
                    proj = (hs.float() @ dv).unsqueeze(-1) * dv
                    hs_new = hs.float() - proj
                    if isinstance(out, tuple):
                        return (hs_new.to(hs.dtype),) + out[1:]
                    return hs_new.to(hs.dtype)
                return hk
            handles.append(tf[L].register_forward_hook(mk(dt)))

        dom_results = {}
        for dm in DOMAINS:
            texts = _eval_texts_for_domain(eval_data, dm, args.max_eval_samples)
            dom_results[dm] = _compute_loss(model, tokenizer, texts) if texts else None
            log(f"    {dm}: {dom_results[dm]}")
        for h in handles: h.remove()
        results[erase] = dom_results

    save_json(results, all_path)
    log(f"  leace: done — {out_dir}")
    return 0


# ============================================================
# Plots (optional; uses utils/visualization and project-root plot_figures.py)
# ============================================================

def do_plots(tag, rnd, state, args):
    rd = res_dir(tag, rnd, args.suffix)
    fd = fig_dir(tag, rnd, args.suffix); fd.mkdir(parents=True, exist_ok=True)
    # delegate to utils.visualization if phase results exist
    try:
        from utils.visualization import (
            plot_compactness, plot_pairwise_similarity_matrix, plot_tsne,
        )
        p1 = json.loads((rd / "phase1_geometry.json").read_text()) \
             if (rd / "phase1_geometry.json").exists() else None
        if p1 and "compactness" in p1:
            plot_compactness(p1["compactness"], save_path=str(fd / "compactness.png"))
        if p1 and "pairwise_cka" in p1:
            # convert str keys back to tuples
            cka = {}
            for k, v in p1["pairwise_cka"].items():
                try:
                    pair = eval(k) if k.startswith("(") else tuple(k.split("_vs_"))
                    cka[pair] = v
                except Exception:
                    pass
            cats = list(state["analysis_hs"].keys()) if state.get("analysis_hs") else DOMAINS
            plot_pairwise_similarity_matrix(cka, cats, title="Pairwise CKA",
                                             save_path=str(fd / "pairwise_cka.png"))
        if p1 and "tsne" in p1:
            coords = np.array(p1["tsne"]["coords"])
            labels = np.array(p1["tsne"]["labels"])
            plot_tsne(coords, labels, DOMAINS, save_path=str(fd / "tsne.png"))
        log(f"  plots: wrote to {fd}")
    except Exception as e:
        log(f"  plots: WARN {e}")
    return 0


# ============================================================
# Main
# ============================================================

ANALYSIS_DEPENDS_ON = {
    "main":   [],
    "causal": ["main"],  # needs Phase 2's neuron_sets
    "mlp":    [],
    "leace":  [],
    "plots":  ["main"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suffix", default="_absfix")
    p.add_argument("--models", nargs="+", choices=list(MODELS.keys()),
                   default=list(MODELS.keys()))
    p.add_argument("--only", default=",".join(ALL_ANALYSES),
                   help=f"comma list from {ALL_ANALYSES}")
    p.add_argument("--trained-only", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-patches", action="store_true")
    p.add_argument("--phase2-src", default=None,
                   help="Path to fixed phase2_localization.py (optional; "
                        "orchestrator uses its own abs-t impl regardless)")
    p.add_argument("--max-eval-samples", type=int, default=200)
    p.add_argument("--n-random",        type=int, default=5)
    p.add_argument("--dtype",           default="float16")
    args = p.parse_args()

    analyses = [a.strip() for a in args.only.split(",")]
    for a in analyses:
        if a not in ALL_ANALYSES:
            sys.exit(f"unknown analysis: {a}")

    log_dir(args.suffix).mkdir(parents=True, exist_ok=True)
    global _LOG_FH
    _LOG_FH = open(log_dir(args.suffix) / f"master_{datetime.now():%Y%m%d_%H%M%S}.log",
                   "a", buffering=1)

    log(f"suffix={args.suffix}  models={args.models}  analyses={analyses}")
    log(f"trained_only={args.trained_only}  force={args.force}")
    log(f"max_eval_samples={args.max_eval_samples}  n_random={args.n_random}")

    # Install fixed phase2 if source provided
    if not args.skip_patches:
        src = Path(args.phase2_src) if args.phase2_src else PROJECT_ROOT / "phase2_localization.py"
        ensure_phase2_fixed_installed(src)

    runs = []
    for tag in args.models:
        runs.append((tag, False))
        if not args.trained_only and MODELS[tag][1]:
            runs.append((tag, True))

    fn_map = {
        "main":   do_main,
        "causal": do_causal,
        "mlp":    do_mlp,
        "leace":  do_leace,
        "plots":  do_plots,
    }

    summary = {}  # (tag,rnd) -> {analysis: rc}

    for idx, (tag, rnd) in enumerate(runs):
        label = f"{tag}{' random' if rnd else ''}"
        banner(f"=== {label} ===", char="#")
        summary[(tag, rnd)] = {}

        # load model once
        cfg = config_for(tag)

        # figure out if we even need the model
        need_model = any(a in analyses for a in ["main", "causal", "mlp", "leace"])
        # Plus extract hidden states if not present
        need_hs = need_model  # all analyses need some HS

        model, tokenizer = None, None
        if need_model:
            log(f"loading model {cfg['model']['name']} (random={rnd})")
            try:
                model, tokenizer = load_model(cfg["model"]["name"], rnd, dtype=args.dtype)
            except Exception as e:
                log(f"FATAL: load failed: {e}")
                for a in analyses: summary[(tag, rnd)][a] = f"load_fail"
                continue

        # extract hidden states (idempotent)
        out_hs = hs_dir(tag, rnd, args.suffix)
        if need_hs:
            try:
                extract_all(model, tokenizer, cfg, out_hs, force=args.force)
            except Exception as e:
                log(f"extract failed: {e}")
                for a in analyses:
                    summary[(tag, rnd)][a] = "extract_fail"
                # still try to proceed on what we have

        localizer_hs, analysis_hs = load_hs(out_hs)
        state = {
            "tag": tag, "rnd": rnd, "config": cfg,
            "model": model, "tokenizer": tokenizer,
            "localizer_hs": localizer_hs, "analysis_hs": analysis_hs,
            "eval_data": None, "neuron_sets": None,
        }

        # load neuron_sets if main ran previously
        p2 = res_dir(tag, rnd, args.suffix) / "phase2_localization.json"
        if p2.exists():
            try:
                state["neuron_sets"] = json.loads(p2.read_text()).get("neuron_sets")
            except Exception:
                pass

        # run each analysis in order (respecting deps)
        run_order = [a for a in ["main", "causal", "mlp", "leace", "plots"] if a in analyses]
        for a in run_order:
            # satisfy deps
            for dep in ANALYSIS_DEPENDS_ON[a]:
                if dep in analyses and summary[(tag, rnd)].get(dep) is None:
                    log(f"  note: {a} depends on {dep}; ensuring it ran first")
            log(f"\n--- {a} ({label}) ---")
            try:
                rc = fn_map[a](tag, rnd, state, args)
            except Exception as e:
                import traceback
                log(f"  {a} FAILED: {e}")
                traceback.print_exc(file=_LOG_FH)
                rc = 1
            summary[(tag, rnd)][a] = rc

        # free model + HF cache before next (tag, rnd)
        if model is not None:
            del model, tokenizer
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Only cleanup HF cache when we're about to switch to a DIFFERENT
        # model tag. trained → random uses the same HF repo, so keeping the
        # cache avoids re-downloading weights.
        next_tag = runs[idx + 1][0] if idx + 1 < len(runs) else None
        if next_tag != tag:
            cleanup_hf_cache()

    # summary
    banner("SUMMARY", char="#")
    cols = [a for a in analyses]
    hdr = f"{'MODEL':<22} {'RUN':<8} " + " ".join(f"{c[:8]:>9}" for c in cols)
    log(hdr); log("-" * len(hdr))
    for (tag, rnd), r in summary.items():
        row = f"{tag:<22} {'random' if rnd else 'trained':<8} "
        def fmt(v):
            if v is None: return "-"
            if v == 0: return "OK"
            return f"F{v}" if isinstance(v, int) else str(v)
        row += " ".join(f"{fmt(r.get(c)):>9}" for c in cols)
        log(row)

    log(f"\nlogs:    {log_dir(args.suffix)}")
    log(f"results: outputs/results{args.suffix}/")


if __name__ == "__main__":
    main()