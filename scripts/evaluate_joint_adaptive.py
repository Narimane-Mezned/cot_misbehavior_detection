"""
PROBLEM 9 — an adaptive adversary that targets the filter AND the threshold
estimator jointly.

R1: "The adaptive attacks do not jointly target the filter and threshold
estimator (Section 6.1)."

WHY THE EXISTING ATTACKS ARE NOT JOINT. poison_whitebox maximises
topk_anomaly_score of each poisoned window, i.e. it pushes individual
calibration scores UP INTO THE TAIL. The deployed defence estimates the
threshold with median + k*MAD, which ignores the tail by construction. So
the "adaptive" attack is adapted to a PERCENTILE estimator, not to the one
actually in use. poison_subthreshold evades the filter but is indifferent to
the estimator. Neither targets both.

WHAT THIS ATTACKER DOES. Its objective is the deployed decision itself:

    margin = tau(poisoned, after the filter) - raw_score(target, poisoned)

and it succeeds when margin >= 0. Because calibrate() sets BOTH feature_mae
(a MEAN, and therefore NOT robust) and the threshold, this single objective
couples three things the defence relies on: the within-window filter, the
error scale, and the median+MAD estimator.

The attacker searches a parameterised poison family

    w[t] <- clip( med + alpha*(trigger - med) + gamma*(w[t] - med),  box )

  alpha  pull toward the trigger      (the sub-threshold lever)
  gamma  stretch the window's own temporal variation, which keeps the window
         internally consistent -- so the filter does not flag it -- while
         making it harder to predict, which inflates feature_mae

and keeps whichever setting maximises the margin against the REAL pipeline
at the REAL pass count. The grid contains (alpha=0.9, gamma=0), which IS
poison_subthreshold, so the joint attacker is at least as strong by
construction; what is measured is how much it gains.

Everything is clipped to constraint_box, so no poisoned timestep is ever an
outlier within its own window.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import random_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_pipeline.deepaccident_loader import DeepAccidentBenignDataset
from src.attacks.adversarial_ml_attacks.pampos_target_wrapper import (
    load_pampos_target_with_canonical_calibration,
)

Z_LOCAL = 1.5
CALIBRATION_SIZE = 300
FRACTION = 0.15
PASSES = [1, 2, 3]
SEEDS = [0, 1, 2]
N_PROBES = 40
PROBE_SEED = 7
GRID = [(0.9, 0.0), (0.9, 2.0), (1.3, 1.0), (0.6, 3.0)]   # (alpha, gamma)


def constraint_box(window, t, z=Z_LOCAL):
    others = np.delete(window, t, axis=0)
    med = np.median(others, axis=0)
    mad = np.median(np.abs(others - med), axis=0) + 1e-8
    half = z * 1.4826 * mad
    return med - half, med + half


def filter_passes(W, rounds, z=Z_LOCAL):
    out = W.copy()
    for _ in range(rounds):
        n, T, _ = out.shape
        flagged = np.zeros((n, T), dtype=bool)
        med = np.zeros_like(out)
        for t in range(T):
            others = np.delete(out, t, axis=1)
            m = np.median(others, axis=1)
            mad = np.median(np.abs(others - m[:, None, :]), axis=1) + 1e-8
            flagged[:, t] = (np.abs(out[:, t, :] - m) / (1.4826 * mad)).max(axis=1) > z
            med[:, t, :] = m
        out = out.copy()
        out[flagged] = med[flagged]
    return out


def est_percentile(s, pct=99.0):
    return float(np.percentile(np.asarray(s), pct))


def est_median_mad(s, k):
    s = np.asarray(s)
    med = np.median(s)
    mad = np.median(np.abs(s - med))
    return float(med + k * 1.4826 * mad)


def fit_k(scores):
    s = np.asarray(scores)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return 3.0 if mad <= 0 else float((est_percentile(s) - med) / mad)


def mean_mae(target):
    """target.feature_mae is a TORCH tensor; np.mean delegates to
    Tensor.mean(axis=...) and torch takes dim=, not axis=."""
    fm = target.feature_mae
    if fm is None:
        return float("nan")
    if hasattr(fm, "detach"):
        fm = fm.detach().cpu().numpy()
    return float(np.mean(np.asarray(fm, dtype=np.float64)))


def score_all(target, windows):
    target.feature_mae = None
    target.calibrate(windows)
    return [target.raw_score(w) for w in windows]


def poison(windows, trigger, fraction, rng, alpha, gamma):
    out = [w.copy() for w in windows]
    T = windows[0].shape[0]
    locs = rng.choice(len(windows) * T,
                      size=max(1, int(fraction * len(windows) * T)), replace=False)
    for loc in locs:
        wi, t = divmod(loc, T)
        w = out[wi]
        lo, hi = constraint_box(w, t)
        med = np.median(np.delete(w, t, axis=0), axis=0)
        v = alpha * (trigger - med) + gamma * (w[t] - med)
        w[t] = np.clip(med + v, lo, hi)
    return out


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["training"]["seq_len"]
    mc = {k: cfg["model"][k] for k in
          ("input_dim", "d_model", "nhead", "num_layers", "dim_feedforward", "dropout")}
    target = load_pampos_target_with_canonical_calibration(REPO_ROOT, mc)
    print("[setup] checkpoint loaded")

    ds = DeepAccidentBenignDataset(data_root=REPO_ROOT / cfg["data"]["raw_dir"],
                                   seq_len=seq_len)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    tr, _ = random_split(ds, [len(ds) - vs, vs], generator=g)
    train_windows = [ds.sequences[i] for i in tr.indices]
    all_windows = [ds.sequences[i] for i in range(len(ds))]
    print(f"[setup] {len(all_windows)} windows, {len(train_windows)} for calibration draws")

    canon_thr = target.threshold
    sc = np.array([target.raw_score(w) for w in all_windows])
    flagged = np.nonzero(sc > canon_thr)[0]
    prng = np.random.default_rng(PROBE_SEED)
    pick = prng.choice(len(flagged), size=min(N_PROBES, len(flagged)), replace=False)
    probes = [np.asarray(all_windows[flagged[i]], dtype=np.float32) for i in sorted(pick)]
    pscore = sc[flagged[sorted(pick)]]
    print(f"[setup] {len(flagged)} flagged; {len(probes)} probes sampled at RANDOM "
          f"(seed {PROBE_SEED})")
    print(f"[setup] probe score   median {np.median(pscore):.3f}   "
          f"all flagged median {np.median(sc[flagged]):.3f}")
    print(f"[setup] contamination {FRACTION:.0%}\n")

    results = defaultdict(dict)
    chosen = defaultdict(lambda: defaultdict(int))

    for p in PASSES:
        hid = {"full": [], "subthreshold": [], "joint": []}
        mae_ratio, tau_ratio, margins = [], [], []
        for seed in SEEDS:
            rng0 = np.random.default_rng(seed)
            idx = rng0.choice(len(train_windows),
                              size=min(CALIBRATION_SIZE, len(train_windows)),
                              replace=False)
            calib = [np.asarray(train_windows[i], dtype=np.float32) for i in idx]
            base = score_all(target, calib)
            k_ref = fit_k(base)
            mae_clean = mean_mae(target)
            cleaned0 = filter_passes(np.stack(calib), p)
            tau_clean = est_median_mad(
                score_all(target, [cleaned0[i] for i in range(len(cleaned0))]), k_ref)

            h = {"full": 0, "subthreshold": 0, "joint": 0}
            for probe in probes:
                trig = probe.mean(axis=0)

                # --- baseline 1: replace timesteps with the trigger outright
                rng = np.random.default_rng(seed + 1000)
                po = [w.copy() for w in calib]
                T = calib[0].shape[0]
                locs = rng.choice(len(calib) * T,
                                  size=max(1, int(FRACTION * len(calib) * T)), replace=False)
                for loc in locs:
                    wi, t = divmod(loc, T)
                    po[wi][t] = trig
                cl = filter_passes(np.stack(po), p)
                s = score_all(target, [cl[i] for i in range(len(cl))])
                if target.raw_score(probe) <= est_median_mad(s, k_ref):
                    h["full"] += 1

                # --- the grid: (0.9, 0.0) is poison_subthreshold
                best, best_m, best_g = None, -np.inf, None
                for (alpha, gamma) in GRID:
                    rng = np.random.default_rng(seed + 1000)
                    po = poison(calib, trig, FRACTION, rng, alpha, gamma)
                    cl = filter_passes(np.stack(po), p)
                    s = score_all(target, [cl[i] for i in range(len(cl))])
                    tau = est_median_mad(s, k_ref)
                    m = tau - target.raw_score(probe)
                    if (alpha, gamma) == (0.9, 0.0) and m >= 0:
                        h["subthreshold"] += 1
                    if m > best_m:
                        best_m, best, best_g = m, (tau, mean_mae(target)), (alpha, gamma)
                margins.append(best_m)
                mae_ratio.append(best[1] / mae_clean)
                tau_ratio.append(best[0] / tau_clean)
                if best_m >= 0:
                    h["joint"] += 1
                    chosen[p][best_g] += 1

            for k in h:
                hid[k].append(100.0 * h[k] / len(probes))

        results[p] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in hid.items()}
        results[p]["mae_ratio"] = float(np.mean(mae_ratio)) if mae_ratio else float("nan")
        results[p]["tau_ratio"] = float(np.mean(tau_ratio)) if tau_ratio else float("nan")
        results[p]["margin_median"] = float(np.median(margins)) if margins else float("nan")
        r = results[p]
        print(f"[{p} pass]  full {r['full'][0]:5.1f}+/-{r['full'][1]:4.1f}   "
              f"sub-threshold {r['subthreshold'][0]:5.1f}+/-{r['subthreshold'][1]:4.1f}   "
              f"JOINT {r['joint'][0]:5.1f}+/-{r['joint'][1]:4.1f}   "
              f"median margin {r['margin_median']:+.3f}", flush=True)

    W = 88
    print("\n" + "=" * W)
    print(f"ADAPTIVE ADVERSARIES AT {FRACTION:.0%} CONTAMINATION — attack success %")
    print("=" * W)
    print(f"{'passes':<10}{'full':<16}{'sub-threshold':<18}{'JOINT':<16}"
          f"{'joint gain':<12}")
    print("-" * W)
    for p in PASSES:
        r = results[p]
        gain = r["joint"][0] - r["subthreshold"][0]
        print(f"{p:<10}{r['full'][0]:<16.1f}{r['subthreshold'][0]:<18.1f}"
              f"{r['joint'][0]:<16.1f}{gain:+.1f}")
    print("-" * W)
    print("  The grid CONTAINS poison_subthreshold, so JOINT >= sub-threshold by")
    print("  construction. The gain is what joint adaptation buys.\n")

    print("=" * W)
    print("THE MECHANISM: what the winning joint poison does to the calibration")
    print("=" * W)
    print(f"{'passes':<10}{'feature_mae x':<18}{'threshold x':<16}"
          f"{'winning (alpha, gamma)':<28}")
    print("-" * W)
    for p in PASSES:
        win = sorted(chosen[p].items(), key=lambda kv: -kv[1])
        wtxt = ", ".join(f"{g}:{c}" for g, c in win[:3]) if win else "-"
        print(f"{p:<10}{results[p]['mae_ratio']:<18.2f}"
              f"{results[p]['tau_ratio']:<16.2f}{wtxt:<28}")
    print("-" * W)
    print("  feature_mae is a MEAN and is not robust; the threshold estimator is")
    print("  median+MAD and is. If feature_mae x >> threshold x, the attack is")
    print("  working through the error scale, which is the half nobody defended.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "joint_adaptive.json", "w") as f:
        json.dump({"fraction": FRACTION, "passes": PASSES, "seeds": SEEDS,
                   "n_probes": len(probes), "grid": GRID,
                   "results": {str(k): v for k, v in results.items()},
                   "chosen": {str(p): {str(g): c for g, c in d.items()}
                              for p, d in chosen.items()}}, f, indent=2)
    print("[done] outputs/results/joint_adaptive.json")


if __name__ == "__main__":
    main()
