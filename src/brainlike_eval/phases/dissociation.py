from __future__ import annotations

import numpy as np

from brainlike_eval.data.loaders import CATEGORIES


def analyze_cross_task_matrices(
    exp1_sweep: dict,
    *,
    k_values: list[int] | None = None,
    n_permutations: int = 5000,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    available = sorted(_available_k(exp1_sweep))
    wanted = k_values or available
    matrices = {
        str(k): extract_cross_task_matrix(
            exp1_sweep,
            k,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for k in wanted
        if k in available
    }
    return {"available_k": available, "matrices": matrices}


def extract_cross_task_matrix(
    exp1_sweep: dict,
    k: int,
    *,
    n_permutations: int = 5000,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    result: dict = {
        "k": k,
        "baseline": {},
        "specific_matrix": {},
        "random_matrix": {},
        "random_std_matrix": {},
        "anti_matrix": {},
        "delta_specific": {},
        "delta_random": {},
        "delta_anti": {},
        "specificity_score": {},
    }
    for domain in CATEGORIES:
        baseline = exp1_sweep.get(domain, {}).get("baseline")
        if baseline:
            result["baseline"] = {d: row["loss"] for d, row in baseline.items() if "loss" in row}
            break
    baseline = result["baseline"]

    fragility_samples = {domain: [] for domain in CATEGORIES}
    random_runs_by_ablate: dict[str, list[dict[str, float]]] = {}

    for ablate in CATEGORIES:
        row = _sweep_row(exp1_sweep, ablate, k)
        if row is None:
            continue
        specific = row.get("domain_specific", {})
        anti = row.get("anti_selective", {})
        result["specific_matrix"][ablate] = {d: _loss(specific, d) for d in CATEGORIES}
        result["anti_matrix"][ablate] = {d: _loss(anti, d) for d in CATEGORIES}

        random_runs = row.get("random_runs", [])
        per_ablate_runs = []
        random_means, random_stds = {}, {}
        for domain in CATEGORIES:
            losses = [_loss(run, domain) for run in random_runs]
            losses = [loss for loss in losses if loss is not None]
            if losses:
                random_means[domain] = float(np.mean(losses))
                random_stds[domain] = float(np.std(losses))
            else:
                random_means[domain] = None
                random_stds[domain] = None
        result["random_matrix"][ablate] = random_means
        result["random_std_matrix"][ablate] = random_stds

        result["delta_specific"][ablate] = {
            d: _delta(result["specific_matrix"][ablate].get(d), baseline.get(d)) for d in CATEGORIES
        }
        result["delta_anti"][ablate] = {
            d: _delta(result["anti_matrix"][ablate].get(d), baseline.get(d)) for d in CATEGORIES
        }
        result["delta_random"][ablate] = {
            d: _delta(result["random_matrix"][ablate].get(d), baseline.get(d)) for d in CATEGORIES
        }

        for run in random_runs:
            run_deltas = {}
            for domain in CATEGORIES:
                delta = _delta(_loss(run, domain), baseline.get(domain))
                if delta is not None:
                    run_deltas[domain] = delta
                    fragility_samples[domain].append(delta)
            if len(run_deltas) == len(CATEGORIES):
                per_ablate_runs.append(run_deltas)
        if per_ablate_runs:
            random_runs_by_ablate[ablate] = per_ablate_runs

        self_delta = result["delta_specific"][ablate].get(ablate)
        off_diag = [result["delta_specific"][ablate].get(d) for d in CATEGORIES if d != ablate]
        off_diag = [value for value in off_diag if value is not None]
        if self_delta is not None and off_diag:
            result["specificity_score"][ablate] = float(self_delta - np.mean(off_diag))

    fragility = {
        domain: float(np.mean(samples)) if samples else None
        for domain, samples in fragility_samples.items()
    }
    result["fragility"] = fragility
    result["fragility_n_samples"] = {domain: len(samples) for domain, samples in fragility_samples.items()}
    result["sigma_matrix"] = _sigma_matrix(result["delta_specific"], fragility)
    _add_interaction_contrast(
        result,
        fragility_samples,
        random_runs_by_ablate,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return result


def _available_k(exp1_sweep: dict) -> set[int]:
    out = set()
    for domain in CATEGORIES:
        sweep = exp1_sweep.get(domain, {}).get("sweep", {})
        out.update(int(k) for k in sweep)
    return out


def _sweep_row(exp1_sweep: dict, domain: str, k: int) -> dict | None:
    sweep = exp1_sweep.get(domain, {}).get("sweep", {})
    return sweep.get(str(k)) or sweep.get(k)


def _loss(payload: dict, domain: str) -> float | None:
    row = payload.get(domain) if isinstance(payload, dict) else None
    if isinstance(row, dict) and row.get("loss") is not None:
        return float(row["loss"])
    if isinstance(row, (int, float)):
        return float(row)
    return None


def _delta(loss: float | None, baseline: float | None) -> float | None:
    if loss is None or baseline is None:
        return None
    return float(loss - baseline)


def _sigma_matrix(delta_specific: dict, fragility: dict) -> dict:
    sigma = {}
    for ablate in CATEGORIES:
        row = {}
        for test in CATEGORIES:
            d_spec = delta_specific.get(ablate, {}).get(test)
            d_self = delta_specific.get(test, {}).get(test)
            d_frag = fragility.get(test)
            if d_spec is None or d_self is None or d_frag is None:
                row[test] = None
                continue
            denom = d_self - d_frag
            row[test] = None if abs(denom) < 1e-8 else float((d_spec - d_frag) / denom)
        sigma[ablate] = row
    return sigma


def _add_interaction_contrast(
    result: dict,
    fragility_samples: dict[str, list[float]],
    random_runs_by_ablate: dict[str, list[dict[str, float]]],
    *,
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> None:
    rng = np.random.RandomState(seed)
    fragility = result["fragility"]
    result["IC"] = {}
    result["IC_pvalue_permutation"] = {}
    result["IC_ci95"] = {}
    result["IC_vs_anti"] = {}
    for ablate in CATEGORIES:
        deltas = result["delta_specific"].get(ablate, {})
        if any(deltas.get(domain) is None or fragility.get(domain) is None for domain in CATEGORIES):
            continue
        excess = {domain: deltas[domain] - fragility[domain] for domain in CATEGORIES}
        ic = float(excess[ablate] - np.mean([excess[d] for d in CATEGORIES if d != ablate]))
        result["IC"][ablate] = ic

        null_runs = random_runs_by_ablate.get(ablate, [])
        if len(null_runs) >= 2:
            null = []
            for _ in range(n_permutations):
                run = null_runs[rng.randint(len(null_runs))]
                null_excess = {d: run[d] - fragility[d] for d in CATEGORIES}
                null.append(null_excess[ablate] - np.mean([null_excess[d] for d in CATEGORIES if d != ablate]))
            count = int(np.sum(np.asarray(null) >= ic))
            result["IC_pvalue_permutation"][ablate] = float((count + 1) / (len(null) + 1))
        else:
            result["IC_pvalue_permutation"][ablate] = None

        boot = []
        for _ in range(n_bootstrap):
            boot_frag = {}
            for domain in CATEGORIES:
                samples = fragility_samples[domain]
                if samples:
                    boot_frag[domain] = float(np.mean(rng.choice(samples, len(samples), replace=True)))
                else:
                    boot_frag[domain] = fragility[domain]
            boot_excess = {domain: deltas[domain] - boot_frag[domain] for domain in CATEGORIES}
            boot.append(boot_excess[ablate] - np.mean([boot_excess[d] for d in CATEGORIES if d != ablate]))
        result["IC_ci95"][ablate] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

        anti = result["delta_anti"].get(ablate, {})
        if all(anti.get(domain) is not None and fragility.get(domain) is not None for domain in CATEGORIES):
            anti_excess = {domain: anti[domain] - fragility[domain] for domain in CATEGORIES}
            anti_ic = float(anti_excess[ablate] - np.mean([anti_excess[d] for d in CATEGORIES if d != ablate]))
            result["IC_vs_anti"][ablate] = {
                "IC_specific": ic,
                "IC_anti": anti_ic,
                "diff": float(ic - anti_ic),
            }


def adaptive_k_crossmodel(
    smaller: dict,
    larger: dict,
    *,
    d_smaller: int,
    d_larger: int,
    ratios: list[float] | None = None,
) -> dict:
    ratios = ratios or [0.01, 0.025, 0.05, 0.10, 0.25]
    ks_small = sorted(int(k) for k in smaller.get("matrices", {}))
    ks_large = sorted(int(k) for k in larger.get("matrices", {}))

    def closest(ks: list[int], target: float) -> int:
        return min(ks, key=lambda k: abs(k - target))

    rows = {}
    for ratio in ratios:
        k_s = closest(ks_small, ratio * d_smaller)
        k_l = closest(ks_large, ratio * d_larger)
        for domain in CATEGORIES:
            s = smaller["matrices"].get(str(k_s), {})
            large = larger["matrices"].get(str(k_l), {})
            rows[f"{ratio}_{domain}"] = {
                "ratio": ratio,
                "k_smaller": k_s,
                "k_larger": k_l,
                "IC_smaller": s.get("IC", {}).get(domain),
                "p_smaller": s.get("IC_pvalue_permutation", {}).get(domain),
                "IC_larger": large.get("IC", {}).get(domain),
                "p_larger": large.get("IC_pvalue_permutation", {}).get(domain),
            }
    return {"d_smaller": d_smaller, "d_larger": d_larger, "ratio_matched_results": rows}
