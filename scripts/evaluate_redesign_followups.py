"""
FOLLOW-UPS TO THE DEFENCE REDESIGN.

The redesign run showed B_decoupled beating A_paper on both columns at one
contamination level with 20 probes. Three things had to be checked before
that is quotable. Two are here.

PART 1 — CONTAMINATION SWEEP.
   The attack-success gap (3.3% vs 0.0%) was about two observations out of
   sixty. Sweep 1% to 30% with more probes and report Wilson intervals, so
   the claim carries its own uncertainty.

PART 2 — DOES A RELEASE-FIXED SCALE SURVIVE DISTRIBUTION SHIFT?
   This is the real-world risk and the honest objection to variant B. The
   release scale was fitted on held-out windows from the SAME scenarios the
   evaluation draws from. A deployed vehicle meets roads it never trained
   on. If the scale is wrong there, the mismatch reopens -- in the other
   direction.

   DeepAccident scenario names carry the map: Town10HD_type001_subtype0001_
   scenario00014. So: fit the release scale and the threshold on windows
   from one set of TOWNS, then measure false alarms on a town held out
   entirely. A manufacturer shipping a model is in exactly that position.

   If B's false-alarm rate holds on an unseen map, the release scale
   transfers and the caveat is answered. If it blows up, the caveat is real
   and belongs in the paper as a limit on the method.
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

from src.data_pipeline.deepaccident_loader import (
    DeepAccidentBenignDataset, parse_label_file, list_scenarios,
    get_frame_number, agent_feature_vector, EGO_TRACK_ID, UNTRACKED_TRACK_ID,
)
from src.attacks.adversarial_ml_attacks.pampos_target_wrapper import (
    load_pampos_target_with_canonical_calibration,
)

Z_LOCAL = 1.5
CALIBRATION_SIZE = 300
PASSES = 2
SEEDS = [0, 1, 2]
N_PROBES = 30
N_FA = 3000
N_RELEASE = 3000
PROBE_SEED = 7
FRACTIONS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30]
VARIANTS = ["A_paper", "B_decoupled"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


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
    return float(med + k * 1.4826 * np.median(np.abs(s - med)))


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


def calibrate_scale(target, windows):
    target.feature_mae = None
    target.calibrate(windows)
    return target.feature_mae


def copy_scale(s):
    return s.clone().detach() if hasattr(s, "clone") else np.array(s, copy=True)


def fit_variant(target, calib, passes, variant, release_mae):
    W = np.stack(calib)
    cl_arr = filter_passes(W, passes) if passes else W
    cl = [cl_arr[i] for i in range(len(cl_arr))]
    if variant == "A_paper":
        scale = calibrate_scale(target, cl)
    else:
        target.feature_mae = release_mae
        scale = release_mae
    return [target.raw_score(w) for w in cl], scale


def score_many(target, windows, scale):
    target.feature_mae = scale
    return np.array([target.raw_score(w) for w in windows])


# ---- windows with scenario / town labels, for PART 2 -------------------------
def load_frames(scenario_type_dir, scenario_name):
    d = scenario_type_dir / "ego_vehicle" / "label" / scenario_name
    out = []
    for f in sorted(d.glob("*.txt"), key=lambda p: get_frame_number(p.name)):
        parsed = parse_label_file(f)
        ego = next((o for o in parsed["objects"] if o["track_id"] == EGO_TRACK_ID), None)
        out.append({"objects": parsed["objects"], "ego_obj": ego})
    return out


def windows_for(frames, seq_len):
    idx = {}
    for fi, fr in enumerate(frames):
        if fr["ego_obj"] is None:
            continue
        for o in fr["objects"]:
            if o["track_id"] in (EGO_TRACK_ID, UNTRACKED_TRACK_ID):
                continue
            idx.setdefault(o["track_id"], []).append((fi, o))
    out = []
    for _, entries in idx.items():
        if len(entries) < seq_len:
            continue
        for s in range(0, len(entries) - seq_len + 1, seq_len):
            chunk = entries[s:s + seq_len]
            out.append(np.array([agent_feature_vector(o, frames[f]["ego_obj"])
                                 for f, o in chunk], dtype=np.float32))
    return out


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["training"]["seq_len"]
    mc = {k: cfg["model"][k] for k in
          ("input_dim", "d_model", "nhead", "num_layers", "dim_feedforward", "dropout")}
    target = load_pampos_target_with_canonical_calibration(REPO_ROOT, mc)
    data_root = REPO_ROOT / cfg["data"]["raw_dir"]

    ds = DeepAccidentBenignDataset(data_root=data_root, seq_len=seq_len)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    tr, va = random_split(ds, [len(ds) - vs, vs], generator=g)
    train_windows = [ds.sequences[i] for i in tr.indices]
    val_windows = [ds.sequences[i] for i in va.indices]
    all_windows = [ds.sequences[i] for i in range(len(ds))]

    rel = [np.asarray(val_windows[i], dtype=np.float32)
           for i in range(min(N_RELEASE, len(val_windows)))]
    release_mae = copy_scale(calibrate_scale(target, rel))
    print(f"[setup] release scale from {len(rel)} held-out benign windows")

    target.feature_mae = release_mae
    sc = np.array([target.raw_score(w) for w in all_windows])
    flagged = np.nonzero(sc > np.percentile(sc, 99.0))[0]
    prng = np.random.default_rng(PROBE_SEED)
    pick = sorted(prng.choice(len(flagged), size=min(N_PROBES, len(flagged)),
                              replace=False))
    probes = [np.asarray(all_windows[flagged[i]], dtype=np.float32) for i in pick]
    print(f"[setup] {len(flagged)} flagged, {len(probes)} probes at RANDOM")

    rng0 = np.random.default_rng(12345)
    fa_idx = rng0.choice(len(all_windows), size=min(N_FA, len(all_windows)), replace=False)
    fa_windows = [np.asarray(all_windows[i], dtype=np.float32) for i in fa_idx]

    # =====================================================================
    # PART 1 — contamination sweep
    # =====================================================================
    print(f"\n[part 1] contamination sweep, {PASSES} passes, "
          f"{len(SEEDS)} seeds x {len(probes)} probes\n")
    hits = defaultdict(lambda: defaultdict(int))
    trials = defaultdict(lambda: defaultdict(int))
    fa_by_variant = defaultdict(list)

    for variant in VARIANTS:
        for seed in SEEDS:
            rs = np.random.default_rng(seed)
            idx = rs.choice(len(train_windows),
                            size=min(CALIBRATION_SIZE, len(train_windows)), replace=False)
            calib = [np.asarray(train_windows[i], dtype=np.float32) for i in idx]
            s_clean, scale = fit_variant(target, calib, PASSES, variant, release_mae)
            k = fit_k(s_clean)
            thr = est_median_mad(s_clean, k)
            fa_by_variant[variant].append(
                100.0 * float((score_many(target, fa_windows, scale) > thr).mean()))
            for frac in FRACTIONS:
                for probe in probes:
                    rp = np.random.default_rng(seed + 1000)
                    po = poison_sub(calib, probe.mean(axis=0), frac, rp)
                    s_po, scale_po = fit_variant(target, po, PASSES, variant, release_mae)
                    thr_po = est_median_mad(s_po, k)
                    if score_many(target, [probe], scale_po)[0] <= thr_po:
                        hits[variant][frac] += 1
                    trials[variant][frac] += 1
        print(f"  {variant} done", flush=True)

    W = 92
    print("\n" + "=" * W)
    print(f"PART 1 — ATTACK SUCCESS vs CONTAMINATION ({PASSES} passes), 95% Wilson CI")
    print("=" * W)
    print(f"{'contamination':<16}" + "".join(f"{v:<36}" for v in VARIANTS))
    print("-" * W)
    for frac in FRACTIONS:
        row = f"{frac:<16.0%}"
        for v in VARIANTS:
            k_, n_ = hits[v][frac], trials[v][frac]
            lo, hi = wilson(k_, n_)
            row += f"{100*k_/n_:>5.1f}%  [{lo:4.1f}, {hi:4.1f}]  ({k_}/{n_})".ljust(36)
        print(row)
    print("-" * W)
    for v in VARIANTS:
        print(f"  {v:<14} false alarms {np.mean(fa_by_variant[v]):.2f}% "
              f"(clean calibration, same scale as its threshold)")
    print()

    # =====================================================================
    # PART 2 — distribution shift: a town the release scale never saw
    # =====================================================================
    print("=" * W)
    print("PART 2 — DOES A RELEASE-FIXED SCALE SURVIVE AN UNSEEN MAP?")
    print("=" * W)
    by_town = defaultdict(list)
    for d in sorted(data_root.glob("*_normal")):
        for s in list_scenarios(d):
            by_town[s.split("_")[0]].append((d, s))
    print("  scenarios per town: " +
          ", ".join(f"{t}={len(v)}" for t, v in sorted(by_town.items())))
    towns = sorted(by_town, key=lambda t: -len(by_town[t]))
    if len(towns) < 2:
        print("  only one town present; distribution-shift test not possible here.")
        return
    held = towns[-1]
    seen = towns[:-1]
    print(f"  HELD OUT: {held} ({len(by_town[held])} scenarios)")
    print(f"  SEEN:     {', '.join(seen)}\n")

    def collect(town_list, cap):
        out = []
        for t in town_list:
            for d, s in by_town[t]:
                out.extend(windows_for(load_frames(d, s), seq_len))
                if len(out) >= cap:
                    return out[:cap]
        return out[:cap]

    seen_w = collect(seen, 6000)
    held_w = collect([held], 3000)
    print(f"  {len(seen_w)} windows from seen towns, {len(held_w)} from {held}")
    if not held_w or len(seen_w) < CALIBRATION_SIZE + 1000:
        print("  not enough windows to run the shift test.")
        return

    rel_shift = copy_scale(calibrate_scale(target, seen_w[:N_RELEASE]))
    pool = seen_w[N_RELEASE:]
    print(f"  release scale refitted on {min(N_RELEASE, len(seen_w))} SEEN-town windows\n")

    print(f"{'variant':<16}{'FA on SEEN towns':<22}{'FA on ' + held:<22}{'ratio':<10}")
    print("-" * W)
    shift = {}
    for variant in VARIANTS:
        fa_in, fa_out = [], []
        for seed in SEEDS:
            rs = np.random.default_rng(seed)
            idx = rs.choice(len(pool), size=min(CALIBRATION_SIZE, len(pool)), replace=False)
            calib = [np.asarray(pool[i], dtype=np.float32) for i in idx]
            s_clean, scale = fit_variant(target, calib, PASSES, variant, rel_shift)
            thr = est_median_mad(s_clean, fit_k(s_clean))
            ref = [pool[i] for i in
                   np.random.default_rng(seed + 5).choice(len(pool),
                                                          size=min(2000, len(pool)),
                                                          replace=False)]
            fa_in.append(100.0 * float((score_many(target, ref, scale) > thr).mean()))
            fa_out.append(100.0 * float((score_many(target, held_w, scale) > thr).mean()))
        a, b = float(np.mean(fa_in)), float(np.mean(fa_out))
        shift[variant] = {"seen": a, "held": b}
        print(f"{variant:<16}{a:<22.2f}{b:<22.2f}{b/a if a else float('nan'):<10.2f}x")
    print("-" * W)
    print("  A ratio near 1 means the scale transfers to an unseen map. A large")
    print("  ratio means a release-fixed scale is wrong off-distribution, and")
    print("  that is a limit on variant B that belongs in the paper.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "redesign_followups.json", "w") as f:
        json.dump({"fractions": FRACTIONS, "passes": PASSES, "seeds": SEEDS,
                   "n_probes": len(probes),
                   "sweep": {v: {str(fr): [hits[v][fr], trials[v][fr]]
                                 for fr in FRACTIONS} for v in VARIANTS},
                   "false_alarms": {v: fa_by_variant[v] for v in VARIANTS},
                   "held_out_town": held, "shift": shift}, f, indent=2)
    print("[done] outputs/results/redesign_followups.json")


if __name__ == "__main__":
    main()
