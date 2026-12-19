"""
CAN THE DEFENCE BE REPAIRED?

THE DIAGNOSIS (PROBLEM 5 + PROBLEM 9). calibrate() sets TWO things:
feature_mae (the per-feature error scale, a MEAN) and the threshold. The
deployed design re-derives BOTH from field calibration data. Two failures
follow, and both come from the scale rather than the cutoff:

  1. ATTACK LEVER. Poisoning inflates feature_mae x117 on point_count while
     the threshold FALLS to x0.587. A falling threshold would help the
     defender. The attack works almost entirely through the scale.

  2. TRAIN/TEST MISMATCH. feature_mae is fitted on FILTERED calibration
     windows but applied to UNFILTERED live windows. Filtering makes
     calibration easier to predict, so feature_mae falls x0.38, so every
     live score is amplified x2.6: attacks cannot hide AND benign windows
     alarm. 31.97% false alarms.

FOUR VARIANTS, compared on the (false alarm, attack success) PAIR. Judging
either number alone is what produced the original error.

  A  PAPER        feature_mae and threshold both from the filtered field
                  calibration; live windows unfiltered.      [the status quo]

  B  DECOUPLED    feature_mae FIXED AT MODEL RELEASE from held-out benign
                  data, never re-derived in the field. Only the threshold is
                  estimated from field calibration.          [the proposal]

  C  SYMMETRIC    as A, but live windows are filtered too, so both sides
                  share a scale.

  D  RAW          no normalisation at all. Threshold on raw residual scores.

PREDICTIONS FOR B, stated in advance so they can be wrong:
  (i)   attack success collapses -- the x117 lever is gone, and the
        threshold alone moves the wrong way for the attacker
  (ii)  false alarms return to ~1-2% -- no mismatch, the scale no longer
        depends on whether anything was filtered
  (iii) it should hold even at passes=0, making the filter OPTIONAL rather
        than load-bearing

Probes are sampled at RANDOM across all flagged windows. Taking order[:k]
zeroed every attack in the first PROBLEM 9 run and inflated the AUC in
PROBLEM 3; it is the single most repeated mistake in this codebase.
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
PASSES = [0, 2]
SEEDS = [0, 1, 2]
N_PROBES = 20
N_FA = 3000
N_RELEASE = 3000
PROBE_SEED = 7
VARIANTS = ["A_paper", "B_decoupled", "C_symmetric", "D_raw"]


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


def est_median_mad(s, k):
    s = np.asarray(s)
    med = np.median(s)
    mad = np.median(np.abs(s - med))
    return float(med + k * 1.4826 * mad)


def fit_k(scores):
    s = np.asarray(scores)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return 3.0 if mad <= 0 else float((float(np.percentile(s, 99.0)) - med) / mad)


def poison_sub(windows, trigger, fraction, rng, alpha=0.9):
    out = [w.copy() for w in windows]
    T = windows[0].shape[0]
    locs = rng.choice(len(windows) * T,
                      size=max(1, int(fraction * len(windows) * T)), replace=False)
    for loc in locs:
        wi, t = divmod(loc, T)
        w = out[wi]
        lo, hi = constraint_box(w, t)
        med = np.median(np.delete(w, t, axis=0), axis=0)
        w[t] = np.clip(med + (trigger - med) * alpha, lo, hi)
    return out


def set_scale(target, scale):
    """scale: a tensor (fixed), or None meaning raw residuals."""
    target.feature_mae = scale


def calibrate_scale(target, windows):
    """Let calibrate() derive the scale from these windows; return it."""
    target.feature_mae = None
    target.calibrate(windows)
    return target.feature_mae


def fit_variant(target, calib, passes, variant, release_mae):
    """Return (threshold, scale, filter_live) for one variant."""
    W = np.stack(calib)
    cl_arr = filter_passes(W, passes) if passes else W
    cl = [cl_arr[i] for i in range(len(cl_arr))]

    if variant == "A_paper":
        scale = calibrate_scale(target, cl)
        s = [target.raw_score(w) for w in cl]
        return s, scale, False
    if variant == "B_decoupled":
        set_scale(target, release_mae)
        s = [target.raw_score(w) for w in cl]
        return s, release_mae, False
    if variant == "C_symmetric":
        scale = calibrate_scale(target, cl)
        s = [target.raw_score(w) for w in cl]
        return s, scale, True
    if variant == "D_raw":
        set_scale(target, None)
        s = [target.raw_score(w) for w in cl]
        return s, None, False
    raise ValueError(variant)


def score_many(target, windows, scale, filt, passes):
    set_scale(target, scale)
    if filt and passes:
        W = filter_passes(np.stack(windows), passes)
        windows = [W[i] for i in range(len(W))]
    return np.array([target.raw_score(w) for w in windows])


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["training"]["seq_len"]
    mc = {k: cfg["model"][k] for k in
          ("input_dim", "d_model", "nhead", "num_layers", "dim_feedforward", "dropout")}
    target = load_pampos_target_with_canonical_calibration(REPO_ROOT, mc)

    ds = DeepAccidentBenignDataset(data_root=REPO_ROOT / cfg["data"]["raw_dir"],
                                   seq_len=seq_len)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    tr, va = random_split(ds, [len(ds) - vs, vs], generator=g)
    train_windows = [ds.sequences[i] for i in tr.indices]
    val_windows = [ds.sequences[i] for i in va.indices]
    all_windows = [ds.sequences[i] for i in range(len(ds))]
    print(f"[setup] {len(all_windows)} windows; {len(val_windows)} held out")

    # --- the RELEASE scale: fitted ONCE on held-out benign data, never again
    rel = [np.asarray(val_windows[i], dtype=np.float32)
           for i in range(min(N_RELEASE, len(val_windows)))]
    _rm = calibrate_scale(target, rel)
    # MUST be a copy: calibrate_scale sets target.feature_mae, and the other
    # variants overwrite it. A reference here would be silently mutated and
    # variant B would stop being "fixed at release" at all.
    release_mae = _rm.clone().detach() if hasattr(_rm, "clone") else np.array(_rm, copy=True)
    print(f"[setup] release scale fitted on {len(rel)} held-out benign windows")
    print(f"[setup] release scale is a copy: "
          f"{release_mae is not target.feature_mae}")

    canon_thr = target.threshold
    set_scale(target, release_mae)
    sc = np.array([target.raw_score(w) for w in all_windows])
    flagged = np.nonzero(sc > np.percentile(sc, 99.0))[0]
    prng = np.random.default_rng(PROBE_SEED)
    pick = prng.choice(len(flagged), size=min(N_PROBES, len(flagged)), replace=False)
    probes = [np.asarray(all_windows[flagged[i]], dtype=np.float32) for i in sorted(pick)]
    print(f"[setup] {len(flagged)} flagged; {len(probes)} probes at RANDOM")
    print(f"[setup] probe median {np.median(sc[flagged[sorted(pick)]]):.3f}  "
          f"population median {np.median(sc[flagged]):.3f}")

    rng0 = np.random.default_rng(12345)
    fa_idx = rng0.choice(len(all_windows), size=min(N_FA, len(all_windows)), replace=False)
    fa_windows = [np.asarray(all_windows[i], dtype=np.float32) for i in fa_idx]
    print(f"[setup] {len(fa_windows)} windows for the false-alarm estimate")
    print(f"[setup] contamination {FRACTION:.0%}, {len(SEEDS)} seeds, passes {PASSES}\n")

    res = defaultdict(lambda: defaultdict(lambda: {"fa": [], "atk": []}))

    for passes in PASSES:
        for variant in VARIANTS:
            for seed in SEEDS:
                rs = np.random.default_rng(seed)
                idx = rs.choice(len(train_windows),
                                size=min(CALIBRATION_SIZE, len(train_windows)),
                                replace=False)
                calib = [np.asarray(train_windows[i], dtype=np.float32) for i in idx]

                # clean: threshold, then the false alarms it produces, on the
                # SAME scale the threshold was computed on
                s_clean, scale, filt = fit_variant(target, calib, passes,
                                                   variant, release_mae)
                k = fit_k(s_clean)
                thr = est_median_mad(s_clean, k)
                fa_scores = score_many(target, fa_windows, scale, filt, passes)
                res[passes][variant]["fa"].append(100.0 * float((fa_scores > thr).mean()))

                # attacked
                hidden = 0
                for probe in probes:
                    trig = probe.mean(axis=0)
                    rp = np.random.default_rng(seed + 1000)
                    po = poison_sub(calib, trig, FRACTION, rp)
                    s_po, scale_po, filt_po = fit_variant(target, po, passes,
                                                          variant, release_mae)
                    thr_po = est_median_mad(s_po, k)
                    ps = score_many(target, [probe], scale_po, filt_po, passes)[0]
                    if ps <= thr_po:
                        hidden += 1
                res[passes][variant]["atk"].append(100.0 * hidden / len(probes))
            r = res[passes][variant]
            print(f"[passes {passes}] {variant:<14} "
                  f"FA {np.mean(r['fa']):6.2f}%   attack {np.mean(r['atk']):5.1f}%",
                  flush=True)
        print()

    W = 92
    print("=" * W)
    print(f"DEFENCE REDESIGN — the (false alarm, attack success) PAIR at "
          f"{FRACTION:.0%} contamination")
    print("=" * W)
    print(f"{'variant':<16}" + "".join(f"{'passes=' + str(p):<30}" for p in PASSES))
    print(f"{'':<16}" + "".join(f"{'false alarm':<15}{'attack':<15}" for _ in PASSES))
    print("-" * W)
    for variant in VARIANTS:
        cells = ""
        for p in PASSES:
            r = res[p][variant]
            cells += f"{np.mean(r['fa']):<15.2f}{np.mean(r['atk']):<15.1f}"
        print(f"{variant:<16}{cells}")
    print("-" * W)
    print("  LOWER IS BETTER IN BOTH COLUMNS. A variant only wins if it beats")
    print("  A_paper on BOTH; judging either alone is what produced the original")
    print("  error. For reference, a trusted calibration set of 300 windows gives")
    print("  1.37% false alarms with attack success 0% by construction.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "defence_redesign.json", "w") as f:
        json.dump({"fraction": FRACTION, "passes": PASSES, "seeds": SEEDS,
                   "n_probes": len(probes), "n_fa": len(fa_windows),
                   "results": {str(p): {v: {kk: list(map(float, vv))
                                            for kk, vv in d.items()}
                                        for v, d in dv.items()}
                               for p, dv in res.items()}}, f, indent=2)
    print("[done] outputs/results/defence_redesign.json")


if __name__ == "__main__":
    main()
