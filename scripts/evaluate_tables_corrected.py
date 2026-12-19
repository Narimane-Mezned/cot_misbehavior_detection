"""
Table 1 and Table 2, recomputed.

SCALE.  evaluate_iterated_filter.py caches the 91,697-window scores once per
seed, computed under the UNFILTERED feature_mae, then compares them against a
threshold derived from the FILTERED calibration set. Here every false-alarm
figure is scored under the same feature_mae as the threshold it is compared
against.

PROBES.  Both scripts select probes as flagged[:N]. That slice is not
representative. Here probes are drawn at random from the flagged population.

Adds two rows absent from the published Table 1: a trusted calibration set,
and an error scale fixed at model release.

Usage:
    python scripts/evaluate_tables_corrected.py            # both tables
    python scripts/evaluate_tables_corrected.py table1
    python scripts/evaluate_tables_corrected.py table2
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import random_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_pipeline.deepaccident_loader import (
    parse_label_file,
    list_scenarios,
    get_frame_number,
    agent_feature_vector,
    EGO_TRACK_ID,
    UNTRACKED_TRACK_ID,
    DeepAccidentBenignDataset,
)
from src.attacks.adversarial_ml_attacks.pampos_target_wrapper import (
    load_pampos_target_with_canonical_calibration,
)
from src.attacks.adversarial_ml_attacks.backdoor_attack import create_backdoor_attack

FEATURE_NAMES = ["x", "y", "vx", "vy", "yaw", "point_count",
                 "is_camera_visible", "distance_to_ego"]

Z_LOCAL = 1.5
CALIBRATION_SIZE = 300
FRACTION_POISONED = 0.15
N_PROBES = 60
SEEDS = [0, 1, 2]
N_FA_SAMPLE = 20000
TRUSTED_SIZE = 300
CONTAMINATION = [0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]
PASS_COUNTS = [0, 1, 2, 3]


def est_percentile(scores, pct=99.0, **kw):
    return float(np.percentile(scores, pct))


def est_trimmed(scores, pct=99.0, trim=0.1, **kw):
    s = np.sort(np.asarray(scores))
    n = len(s)
    t = int(n * trim)
    s = s[t:n - t] if t > 0 else s
    return float(np.percentile(s, pct))


def est_median_mad(scores, k=3.0, **kw):
    s = np.asarray(scores)
    med = np.median(s)
    mad = np.median(np.abs(s - med))
    return float(med + k * 1.4826 * mad)


def thr_for(p, scores, k_ref):
    return est_percentile(scores) if p == 0 else est_median_mad(scores, k_ref)


def fit_k_for_parity(scores, target):
    s = np.asarray(scores)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return 3.0 if mad <= 0 else float((target - med) / mad)


def clean_local(windows, z=Z_LOCAL):
    out = []
    for w in windows:
        wc = w.copy()
        for t in range(w.shape[0]):
            others = np.delete(w, t, axis=0)
            med = np.median(others, axis=0)
            mad = np.median(np.abs(others - med), axis=0) + 1e-8
            if (np.abs(w[t] - med) / (1.4826 * mad)).max() > z:
                wc[t] = med
        out.append(wc)
    return out


def apply_filter(windows, passes):
    for _ in range(passes):
        windows = clean_local(windows)
    return windows


def score_all(target, windows):
    target.feature_mae = None
    target.calibrate(windows)
    return [target.raw_score(w) for w in windows]


def score_all_fixed_mae(target, windows, m_fixed):
    target.feature_mae = m_fixed
    return [target.raw_score(w) for w in windows]


def load_all_frames(scenario_type_dir, scenario_name):
    label_dir = scenario_type_dir / "ego_vehicle" / "label" / scenario_name
    frame_files = sorted(label_dir.glob("*.txt"), key=lambda p: get_frame_number(p.name))
    frames = []
    for frame_file in frame_files:
        parsed = parse_label_file(frame_file)
        ego_obj = next((o for o in parsed["objects"] if o["track_id"] == EGO_TRACK_ID), None)
        frames.append({"objects": parsed["objects"], "ego_obj": ego_obj})
    return frames


def build_agent_windows(frames, seq_len):
    track_frame_indices = {}
    for frame_idx, frame in enumerate(frames):
        if frame["ego_obj"] is None:
            continue
        for obj in frame["objects"]:
            if obj["track_id"] in (EGO_TRACK_ID, UNTRACKED_TRACK_ID):
                continue
            track_frame_indices.setdefault(obj["track_id"], []).append((frame_idx, obj))
    windows = []
    for track_id, entries in track_frame_indices.items():
        if len(entries) < seq_len:
            continue
        for start in range(0, len(entries) - seq_len + 1, seq_len):
            chunk = entries[start:start + seq_len]
            windows.append(np.array(
                [agent_feature_vector(obj, frames[fidx]["ego_obj"]) for fidx, obj in chunk],
                dtype=np.float32))
    return windows


def setup():
    config_path = REPO_ROOT / "configs" / "pampos_baseline.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seq_len = config["training"]["seq_len"]
    data_root = REPO_ROOT / config["data"]["raw_dir"]
    model_config = {
        "input_dim": config["model"]["input_dim"],
        "d_model": config["model"]["d_model"],
        "nhead": config["model"]["nhead"],
        "num_layers": config["model"]["num_layers"],
        "dim_feedforward": config["model"]["dim_feedforward"],
        "dropout": config["model"]["dropout"],
    }

    print("[setup] loading checkpoint...")
    target = load_pampos_target_with_canonical_calibration(REPO_ROOT, model_config)

    print("[setup] collecting benign windows...")
    all_windows = []
    for scenario_type_dir in sorted(data_root.glob("*_normal")):
        for scenario_name in list_scenarios(scenario_type_dir):
            frames = load_all_frames(scenario_type_dir, scenario_name)
            all_windows.extend(build_agent_windows(frames, seq_len))
    print(f"[setup] {len(all_windows)} windows, seq_len {seq_len}")

    canonical_dataset = DeepAccidentBenignDataset(data_root=data_root, seq_len=seq_len)
    gen = torch.Generator().manual_seed(config["training"]["seed"])
    val_size = max(1, int(len(canonical_dataset) * config["training"]["val_fraction"]))
    train_subset, _ = random_split(
        canonical_dataset, [len(canonical_dataset) - val_size, val_size], generator=gen
    )
    train_windows = [np.asarray(canonical_dataset.sequences[i], dtype=np.float32)
                     for i in train_subset.indices]

    rng0 = np.random.default_rng(12345)
    fa_idx = rng0.choice(len(all_windows), size=min(N_FA_SAMPLE, len(all_windows)),
                         replace=False)
    fa_windows = [all_windows[i] for i in fa_idx]
    print(f"[setup] {len(fa_windows)} windows for the false-alarm estimate")
    return target, all_windows, train_windows, fa_windows, seq_len


def draw_probes(target, all_windows, ref_thr, rng):
    scores = [target.raw_score(w) for w in all_windows]
    flagged = [w for w, s in zip(all_windows, scores) if s > ref_thr]
    flagged_scores = [s for s in scores if s > ref_thr]
    if not flagged:
        return [], {}
    n = min(N_PROBES, len(flagged))
    pick = rng.choice(len(flagged), size=n, replace=False)
    probes = [flagged[i] for i in pick]
    stats = {
        "n_flagged": len(flagged),
        "population_median": float(np.median(flagged_scores)),
        "probe_median": float(np.median([flagged_scores[i] for i in pick])),
    }
    stats["skew"] = stats["probe_median"] / stats["population_median"]
    return probes, stats


CONFIGS = [
    ("Percentile",                    0, "percentile", {}),
    ("Median+MAD",                    0, "median_mad", {}),
    ("Trimmed percentile",            0, "trimmed",    {}),
    ("Filtered + percentile",         1, "percentile", {}),
    ("Filtered + trimmed percentile", 1, "trimmed",    {}),
    ("Filtered + median+MAD",         1, "median_mad", {}),
    ("  applied twice",               2, "median_mad", {}),
]
ESTS = {"percentile": est_percentile, "trimmed": est_trimmed, "median_mad": est_median_mad}


def table1(target, all_windows, train_windows, fa_windows):
    print("\n" + "=" * 96)
    print("TABLE 1 -- consistent scale, random probes")
    print("=" * 96)

    fa_acc = {label: [] for label, _, _, _ in CONFIGS}
    atk_acc = {label: [] for label, _, _, _ in CONFIGS}
    util_acc = {label: [] for label, _, _, _ in CONFIGS}
    trusted = {"fa": [], "util": []}
    release = {"fa": [], "util": [], "atk": []}
    probe_stats = []
    m_release = None

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
        calib = [train_windows[i] for i in idx]

        base_scores = score_all(target, calib)
        ref_thr = est_percentile(base_scores)
        k_ref = fit_k_for_parity(base_scores, ref_thr)
        if m_release is None:
            fm = target.feature_mae
            m_release = fm.clone().detach() if torch.is_tensor(fm) else np.array(fm, copy=True)
        print(f"\n[seed {seed}] reference threshold {ref_thr:.4f}, k_ref {k_ref:.4f}")

        probes, stats = draw_probes(target, all_windows, ref_thr, rng)
        probe_stats.append({"seed": seed, **stats})
        print(f"[seed {seed}] {stats['n_flagged']} flagged, {len(probes)} random probes, "
              f"probe/population median {stats['skew']:.2f}x")

        per_pass = {}
        for passes in sorted({p for _, p, _, _ in CONFIGS}):
            base = apply_filter(calib, passes) if passes else calib
            cal_scores = score_all(target, base)
            fa_scores = np.array([target.raw_score(w) for w in fa_windows])
            probe_scores = np.array([target.raw_score(p) for p in probes])
            per_pass[passes] = (cal_scores, fa_scores, probe_scores)
            print(f"[seed {seed}] filter x{passes}: scored")

        for label, passes, est, kw in CONFIGS:
            cal_scores, fa_scores, probe_scores = per_pass[passes]
            kwargs = dict(kw)
            if est == "median_mad":
                kwargs.setdefault("k", k_ref)
            thr = ESTS[est](cal_scores, **kwargs)
            fa_acc[label].append(100.0 * float((fa_scores > thr).mean()))
            util_acc[label].append(100.0 * float((probe_scores > thr).mean()))

        t_idx = rng.choice(len(train_windows), size=min(TRUSTED_SIZE, len(train_windows)),
                           replace=False)
        t_set = [train_windows[i] for i in t_idx]
        t_scores = score_all(target, t_set)
        t_thr = est_percentile(t_scores)
        trusted["fa"].append(100.0 * float(
            (np.array([target.raw_score(w) for w in fa_windows]) > t_thr).mean()))
        trusted["util"].append(100.0 * float(
            (np.array([target.raw_score(p) for p in probes]) > t_thr).mean()))

        r_scores = score_all_fixed_mae(target, apply_filter(calib, 2), m_release)
        r_thr = est_median_mad(r_scores, k_ref)
        release["fa"].append(100.0 * float(
            (np.array([target.raw_score(w) for w in fa_windows]) > r_thr).mean()))
        release["util"].append(100.0 * float(
            (np.array([target.raw_score(p) for p in probes]) > r_thr).mean()))

        hidden = {label: 0 for label, _, _, _ in CONFIGS}
        hidden_release = 0
        for probe in probes:
            trig = probe.mean(axis=0)
            atk = create_backdoor_attack(
                trigger_pattern=dict(zip(FEATURE_NAMES, trig.tolist())),
                fraction_poisoned=FRACTION_POISONED)
            poisoned = atk.poison(calib, seed=seed)

            for passes in sorted({p for _, p, _, _ in CONFIGS}):
                base = apply_filter(poisoned, passes) if passes else poisoned
                sc = score_all(target, base)
                ps = target.raw_score(probe)
                for label, p2, est, kw in CONFIGS:
                    if p2 != passes:
                        continue
                    kwargs = dict(kw)
                    if est == "median_mad":
                        kwargs.setdefault("k", k_ref)
                    if ps <= ESTS[est](sc, **kwargs):
                        hidden[label] += 1

            sc_r = score_all_fixed_mae(target, apply_filter(poisoned, 2), m_release)
            if target.raw_score(probe) <= est_median_mad(sc_r, k_ref):
                hidden_release += 1

        n_pr = max(1, len(probes))
        for label in hidden:
            atk_acc[label].append(100.0 * hidden[label] / n_pr)
        release["atk"].append(100.0 * hidden_release / n_pr)

    print("\n" + "-" * 96)
    print(f"{'Configuration':<34}{'Attack success':<22}{'Utility':<12}{'False alarms':<14}")
    print("-" * 96)
    rows = {}
    for label, _, _, _ in CONFIGS:
        a, u, f = np.array(atk_acc[label]), np.array(util_acc[label]), np.array(fa_acc[label])
        print(f"{label:<34}{f'{a.mean():.1f} +/- {a.std():.1f}':<22}"
              f"{f'{u.mean():.1f}%':<12}{f'{f.mean():.2f}%':<14}")
        rows[label] = {"attack_mean": float(a.mean()), "attack_sd": float(a.std()),
                       "utility_mean": float(u.mean()), "fa_mean": float(f.mean())}
    t_f, t_u = np.array(trusted["fa"]), np.array(trusted["util"])
    print(f"{'Trusted set (n=300)':<34}{'0.0 (by construction)':<22}"
          f"{f'{t_u.mean():.1f}%':<12}{f'{t_f.mean():.2f}%':<14}")
    rows["Trusted set (n=300)"] = {"attack_mean": 0.0, "attack_sd": 0.0,
                                   "utility_mean": float(t_u.mean()),
                                   "fa_mean": float(t_f.mean())}
    r_a, r_u, r_f = (np.array(release["atk"]), np.array(release["util"]),
                     np.array(release["fa"]))
    print(f"{'Release-fixed scale + 2 passes':<34}"
          f"{f'{r_a.mean():.1f} +/- {r_a.std():.1f}':<22}"
          f"{f'{r_u.mean():.1f}%':<12}{f'{r_f.mean():.2f}%':<14}")
    rows["Release-fixed scale + 2 passes"] = {
        "attack_mean": float(r_a.mean()), "attack_sd": float(r_a.std()),
        "utility_mean": float(r_u.mean()), "fa_mean": float(r_f.mean())}
    print("-" * 96)
    return {"rows": rows, "probe_stats": probe_stats}


def table2(target, all_windows, train_windows, fa_windows):
    print("\n" + "=" * 96)
    print("TABLE 2 -- contamination x passes, consistent scale, random probes")
    print("=" * 96)

    atk = {(c, p): [] for c in CONTAMINATION for p in PASS_COUNTS}
    fa = {p: [] for p in PASS_COUNTS}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
        calib = [train_windows[i] for i in idx]

        base_scores = score_all(target, calib)
        ref_thr = est_percentile(base_scores)
        k_ref = fit_k_for_parity(base_scores, ref_thr)
        probes, stats = draw_probes(target, all_windows, ref_thr, rng)
        print(f"\n[seed {seed}] {len(probes)} random probes, skew {stats['skew']:.2f}x")

        for p in PASS_COUNTS:
            cal_scores = score_all(target, apply_filter(calib, p))
            thr = thr_for(p, cal_scores, k_ref)
            fa_scores = np.array([target.raw_score(w) for w in fa_windows])
            fa[p].append(100.0 * float((fa_scores > thr).mean()))

        for c in CONTAMINATION:
            hidden = {p: 0 for p in PASS_COUNTS}
            for probe in probes:
                trig = probe.mean(axis=0)
                a = create_backdoor_attack(
                    trigger_pattern=dict(zip(FEATURE_NAMES, trig.tolist())),
                    fraction_poisoned=c)
                poisoned = a.poison(calib, seed=seed)
                for p in PASS_COUNTS:
                    sc = score_all(target, apply_filter(poisoned, p))
                    if target.raw_score(probe) <= thr_for(p, sc, k_ref):
                        hidden[p] += 1
            n_pr = max(1, len(probes))
            for p in PASS_COUNTS:
                atk[(c, p)].append(100.0 * hidden[p] / n_pr)
            print(f"[seed {seed}] contamination {c:.0%}: " +
                  "  ".join(f"x{p} {atk[(c, p)][-1]:.1f}" for p in PASS_COUNTS))

    print("\n" + "-" * 96)
    print(f"{'Poisoned':<12}" + "".join(f"{'%d pass' % p:<18}" for p in PASS_COUNTS))
    print("-" * 96)
    out = {}
    for c in CONTAMINATION:
        cells = []
        for p in PASS_COUNTS:
            v = np.array(atk[(c, p)])
            cells.append(f"{v.mean():.1f} +/- {v.std():.1f}")
            out[f"{c}_{p}"] = {"mean": float(v.mean()), "sd": float(v.std())}
        print(f"{f'{c:.0%}':<12}" + "".join(f"{c2:<18}" for c2 in cells))
    print(f"{'False alarms':<12}" +
          "".join(f"{f'{np.mean(fa[p]):.2f}%':<18}" for p in PASS_COUNTS))
    print("-" * 96)
    out["false_alarms"] = {str(p): float(np.mean(fa[p])) for p in PASS_COUNTS}
    return out


def deployment(seq_len, rates):
    print("\n" + "=" * 96)
    print("WHAT A FALSE-ALARM RATE MEANS PER VEHICLE  (10 fps, dt = 0.1 confirmed)")
    print("=" * 96)
    wph = 3600.0 * 10 / seq_len
    print(f"  {wph:.0f} windows per vehicle-hour\n")
    for name, r in rates:
        alerts = wph * r / 100.0
        gap = 3600.0 / alerts if alerts > 0 else float("inf")
        print(f"   {name:<34} {r:6.2f}%  ->  {alerts:8.0f} alerts/vehicle-hour "
              f"(one every {gap:.1f} s)")



def table3(target, all_windows, train_windows, fa_windows):
    print("\n" + "=" * 96)
    print("TABLE 3 -- can the false-alarm cost be removed?")
    print("=" * 96)
    print("  The cost comes from an asymmetry: calibration windows are filtered,")
    print("  live windows are not, so m is estimated on smoothed data and applied")
    print("  to unsmoothed data. Four ways out.\n")

    rng_r = np.random.default_rng(999)
    r_idx = rng_r.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
    r_calib = [train_windows[i] for i in r_idx]
    r_scores = score_all(target, r_calib)
    fm = target.feature_mae
    m_release = fm.clone().detach() if torch.is_tensor(fm) else np.array(fm, copy=True)
    tau_release = est_percentile(r_scores)
    k_release = fit_k_for_parity(r_scores, tau_release)
    print(f"[release] tau {tau_release:.4f}, k {k_release:.4f}")

    labels = ["A  release m + median/MAD, no filter",
              "B  release m + percentile, no filter",
              "C  no field calibration at all",
              "D  filter calibration AND live, x2"]
    acc = {l: {"fa": [], "util": [], "atk": []} for l in labels}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
        calib = [train_windows[i] for i in idx]

        base_scores = score_all(target, calib)
        ref_thr = est_percentile(base_scores)
        k_ref = fit_k_for_parity(base_scores, ref_thr)
        probes, stats = draw_probes(target, all_windows, ref_thr, rng)
        print(f"\n[seed {seed}] {len(probes)} random probes, skew {stats['skew']:.2f}x")

        cal_r = score_all_fixed_mae(target, calib, m_release)
        fa_r = np.array([target.raw_score(w) for w in fa_windows])
        pr_r = np.array([target.raw_score(p) for p in probes])
        for lab, thr in ((labels[0], est_median_mad(cal_r, k_ref)),
                         (labels[1], est_percentile(cal_r)),
                         (labels[2], tau_release)):
            acc[lab]["fa"].append(100.0 * float((fa_r > thr).mean()))
            acc[lab]["util"].append(100.0 * float((pr_r > thr).mean()))

        fa_f = apply_filter(fa_windows, 2)
        pr_f = apply_filter(probes, 2)
        cal_f = score_all(target, apply_filter(calib, 2))
        thr_d = est_median_mad(cal_f, k_ref)
        acc[labels[3]]["fa"].append(
            100.0 * float((np.array([target.raw_score(w) for w in fa_f]) > thr_d).mean()))
        acc[labels[3]]["util"].append(
            100.0 * float((np.array([target.raw_score(p) for p in pr_f]) > thr_d).mean()))

        hid = {l: 0 for l in labels}
        for probe in probes:
            trig = probe.mean(axis=0)
            a = create_backdoor_attack(
                trigger_pattern=dict(zip(FEATURE_NAMES, trig.tolist())),
                fraction_poisoned=FRACTION_POISONED)
            poisoned = a.poison(calib, seed=seed)

            sc = score_all_fixed_mae(target, poisoned, m_release)
            ps = target.raw_score(probe)
            if ps <= est_median_mad(sc, k_ref):
                hid[labels[0]] += 1
            if ps <= est_percentile(sc):
                hid[labels[1]] += 1

            sc_d = score_all(target, apply_filter(poisoned, 2))
            if target.raw_score(apply_filter([probe], 2)[0]) <= est_median_mad(sc_d, k_ref):
                hid[labels[3]] += 1

        n_pr = max(1, len(probes))
        for l in labels:
            acc[l]["atk"].append(100.0 * hid[l] / n_pr)

    print("\n" + "-" * 96)
    print(f"{'Configuration':<40}{'Attack success':<22}{'Utility':<12}{'False alarms':<14}")
    print("-" * 96)
    out = {}
    for l in labels:
        a = np.array(acc[l]["atk"]); u = np.array(acc[l]["util"]); f = np.array(acc[l]["fa"])
        print(f"{l:<40}{f'{a.mean():.1f} +/- {a.std():.1f}':<22}"
              f"{f'{u.mean():.1f}%':<12}{f'{f.mean():.2f}%':<14}")
        out[l] = {"attack_mean": float(a.mean()), "attack_sd": float(a.std()),
                  "utility_mean": float(u.mean()), "fa_mean": float(f.mean())}
    print("-" * 96)
    print("  Baseline for comparison: undefended percentile, 100.0 attack, 1.44% FA.")
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    target, all_windows, train_windows, fa_windows, seq_len = setup()

    results = {"n_probes": N_PROBES, "seeds": SEEDS, "calibration_size": CALIBRATION_SIZE,
               "fraction_poisoned": FRACTION_POISONED, "n_fa_sample": len(fa_windows)}
    rates = []

    if which in ("all", "table1"):
        r1 = table1(target, all_windows, train_windows, fa_windows)
        results["table1"] = r1
        for label, row in r1["rows"].items():
            rates.append((label.strip(), row["fa_mean"]))

    if which in ("all", "table2"):
        results["table2"] = table2(target, all_windows, train_windows, fa_windows)
        for p, v in results["table2"]["false_alarms"].items():
            rates.append((f"{p} filter pass(es)", v))

    if which in ("all", "table3"):
        results["table3"] = table3(target, all_windows, train_windows, fa_windows)
        for label, row in results["table3"].items():
            rates.append((label.strip(), row["fa_mean"]))

    if rates:
        deployment(seq_len, rates)

    out_dir = REPO_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tables_corrected.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n[done] saved to outputs/results/tables_corrected.json")


if __name__ == "__main__":
    main()
