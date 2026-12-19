"""
Iso-false-alarm defence frontier  (Problem 4, answering SAC reviewer 1).

REVIEWER 1
    "The defense raises benign false alarms from 1.19% to 7.86% (Table 1).
     Although the paper tests lower percentile thresholds, their false-alarm
     rates are not reported. A comparison at the same false-alarm rate is
     needed to show what the defense adds beyond making the detector more
     sensitive."

The criticism is a confound, and it is fair. A defence that flags more things
will also flag the attack more often. Until the false-alarm rate is held
fixed, no claim about the filter's contribution can be separated from the
claim that the detector was simply made more sensitive.

WHY THE PAPER COULD NOT ANSWER IT
    evaluate_calibration_methods.py measures attack success and utility but
    never measures the benign false-alarm rate. Nothing in the repository
    reports all three for one configuration, so the frontier could not be
    drawn.

WHAT THIS SCRIPT DOES
    For every configuration it measures the same three quantities on the same
    draws: benign false alarms, attack success, utility retained. Then it
    sweeps the UNDEFENDED percentile until its false-alarm rate matches each
    defended configuration's, and reports what the attack achieves there.

SUBSET VOTING is the baseline implied by Scholten & Gunnemann, "Provably
Reliable Conformal Prediction Sets in the Presence of Data Poisoning"
(arXiv:2410.09878), which Reviewer 2's novelty complaint points at.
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

FEATURE_NAMES = ["x", "y", "vx", "vy", "yaw", "point_count", "is_camera_visible", "distance_to_ego"]

Z_LOCAL = 1.5
CALIBRATION_SIZE = 300
FRACTION_POISONED = 0.15
N_PROBES = 20
SEEDS = [0, 1, 2]
N_FA_SAMPLE = 20000
UNDEFENDED_PERCENTILES = [90.0, 92.0, 94.0, 95.0, 96.0, 97.0, 98.0, 98.5, 99.0, 99.5, 99.9]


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


def est_subset_vote(scores, n_subsets=5, pct=99.0, **kw):
    s = np.asarray(scores)
    if len(s) < n_subsets * 2:
        return est_percentile(s, pct)
    parts = np.array_split(s, n_subsets)
    return float(np.median([np.percentile(p, pct) for p in parts]))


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


def build_configs():
    cfg = []
    for pct in UNDEFENDED_PERCENTILES:
        cfg.append((f"undefended percentile p{pct:g}", 0, "percentile", {"pct": pct}))
    cfg += [
        ("trimmed percentile",            0, "trimmed",     {}),
        ("median+MAD",                    0, "median_mad",  {}),
        ("subset vote k=3",               0, "subset",      {"n_subsets": 3}),
        ("subset vote k=5",               0, "subset",      {"n_subsets": 5}),
        ("subset vote k=10",              0, "subset",      {"n_subsets": 10}),
        ("filtered 1x + percentile",      1, "percentile",  {}),
        ("filtered 1x + median+MAD",      1, "median_mad",  {}),
        ("filtered 2x + median+MAD",      2, "median_mad",  {}),
        ("filtered 2x + percentile",      2, "percentile",  {}),
        ("filtered 1x + subset vote k=5", 1, "subset",      {"n_subsets": 5}),
    ]
    return cfg


def main():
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
    print(f"[setup] {len(all_windows)} windows")

    canonical_dataset = DeepAccidentBenignDataset(data_root=data_root, seq_len=seq_len)
    gen = torch.Generator().manual_seed(config["training"]["seed"])
    val_size = max(1, int(len(canonical_dataset) * config["training"]["val_fraction"]))
    train_subset, _ = random_split(
        canonical_dataset, [len(canonical_dataset) - val_size, val_size], generator=gen
    )
    train_windows = [canonical_dataset.sequences[i] for i in train_subset.indices]

    rng0 = np.random.default_rng(12345)
    fa_idx = rng0.choice(len(all_windows), size=min(N_FA_SAMPLE, len(all_windows)), replace=False)
    fa_windows = [all_windows[i] for i in fa_idx]
    print(f"[setup] {len(fa_windows)} windows sampled for the false-alarm rate")

    configs = build_configs()
    ESTS = {"percentile": est_percentile, "trimmed": est_trimmed,
            "median_mad": est_median_mad, "subset": est_subset_vote}

    fa_acc = {label: [] for label, _, _, _ in configs}
    atk_acc = {label: [] for label, _, _, _ in configs}
    util_acc = {label: [] for label, _, _, _ in configs}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
        calib = [train_windows[i] for i in idx]

        base_scores = score_all(target, calib)
        ref_thr = est_percentile(base_scores)
        k_ref = fit_k_for_parity(base_scores, ref_thr)
        print(f"\n[seed {seed}] reference threshold {ref_thr:.4f}, k_ref {k_ref:.4f}")

        all_scores = [target.raw_score(w) for w in all_windows]
        flagged = sorted([(w, s) for w, s in zip(all_windows, all_scores) if s > ref_thr],
                         key=lambda p: p[1], reverse=True)
        if not flagged:
            continue
        n_pr = min(N_PROBES, len(flagged))
        probes = [w for w, _ in flagged[:n_pr]]
        print(f"[seed {seed}] {len(flagged)} flagged, using {n_pr} probes")

        per_pass = {}
        for passes in sorted({p for _, p, _, _ in configs}):
            base = apply_filter(calib, passes) if passes else calib
            cal_scores = score_all(target, base)
            fa_scores = np.array([target.raw_score(w) for w in fa_windows])
            probe_scores = np.array([target.raw_score(p) for p in probes])
            per_pass[passes] = (cal_scores, fa_scores, probe_scores)
            print(f"[seed {seed}] filter x{passes}: calibration and "
                  f"{len(fa_windows)} FA windows scored")

        for label, passes, est, kw in configs:
            cal_scores, fa_scores, probe_scores = per_pass[passes]
            kwargs = dict(kw)
            if est == "median_mad":
                kwargs.setdefault("k", k_ref)
            thr = ESTS[est](cal_scores, **kwargs)
            fa_acc[label].append(float((fa_scores > thr).mean()))
            util_acc[label].append(float((probe_scores > thr).mean()))

        hidden = {label: 0 for label, _, _, _ in configs}
        for probe in probes:
            trig = probe.mean(axis=0)
            atk = create_backdoor_attack(
                trigger_pattern=dict(zip(FEATURE_NAMES, trig.tolist())),
                fraction_poisoned=FRACTION_POISONED)
            poisoned = atk.poison(calib, seed=seed)

            for passes in sorted({p for _, p, _, _ in configs}):
                base = apply_filter(poisoned, passes) if passes else poisoned
                sc = score_all(target, base)
                probe_score = target.raw_score(probe)
                for label, p2, est, kw in configs:
                    if p2 != passes:
                        continue
                    kwargs = dict(kw)
                    if est == "median_mad":
                        kwargs.setdefault("k", k_ref)
                    if probe_score <= ESTS[est](sc, **kwargs):
                        hidden[label] += 1

        for label in hidden:
            atk_acc[label].append(hidden[label] / n_pr)

    print("\n" + "=" * 92)
    print("DEFENCE FRONTIER -- all three quantities measured on the same draws")
    print("=" * 92)
    print(f"{'configuration':<34}{'benign FA %':<16}{'attack success %':<22}{'utility %':<12}")
    print("-" * 92)

    summary = {}
    for label, _, _, _ in configs:
        if not fa_acc[label]:
            continue
        fa = np.array(fa_acc[label]) * 100
        a = np.array(atk_acc[label]) * 100 if atk_acc[label] else np.array([np.nan])
        u = np.array(util_acc[label]) * 100
        print(f"{label:<34}{fa.mean():>7.2f}        "
              f"{a.mean():>6.1f} +/- {a.std():<10.1f}{u.mean():>7.1f}")
        summary[label] = {"fa_mean": float(fa.mean()), "fa_std": float(fa.std()),
                          "attack_mean": float(a.mean()), "attack_std": float(a.std()),
                          "utility_mean": float(u.mean())}
    print("-" * 92)

    print("\n" + "=" * 92)
    print("ISO-FALSE-ALARM COMPARISON -- what does the filter add beyond sensitivity?")
    print("=" * 92)

    undef = [(lbl, summary[lbl]) for lbl in summary if lbl.startswith("undefended")]
    undef.sort(key=lambda p: p[1]["fa_mean"])
    iso = {}
    if undef:
        xs = np.array([u[1]["fa_mean"] for u in undef])
        ys = np.array([u[1]["attack_mean"] for u in undef])

        print(f"{'defended configuration':<34}{'its FA %':<12}"
              f"{'its attack %':<16}{'plain thr. at same FA':<24}{'verdict':<10}")
        print("-" * 92)
        for label in summary:
            if label.startswith("undefended"):
                continue
            fa = summary[label]["fa_mean"]
            atk = summary[label]["attack_mean"]
            matched = float(np.interp(fa, xs, ys))
            better = atk < matched - 1e-9
            print(f"{label:<34}{fa:>7.2f}     {atk:>7.1f}         "
                  f"{matched:>10.1f}              {'BETTER' if better else 'no gain'}")
            iso[label] = {"fa": fa, "attack": atk, "undefended_at_same_fa": matched,
                          "beats_plain_threshold": bool(better)}
        print("-" * 92)
        print("\n'BETTER' means the configuration suppresses the attack more than simply")
        print("lowering a plain threshold to the same false-alarm rate would. Any row")
        print("marked 'no gain' is a configuration whose protection is explained by")
        print("sensitivity alone, and must not be presented as a defence.")

    out_dir = REPO_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "iso_fa_frontier.json", "w") as f:
        json.dump({
            "seeds": SEEDS,
            "n_probes": N_PROBES,
            "fraction_poisoned": FRACTION_POISONED,
            "calibration_size": CALIBRATION_SIZE,
            "n_fa_sample": len(fa_windows),
            "undefended_percentiles": UNDEFENDED_PERCENTILES,
            "frontier": summary,
            "iso_fa": iso,
        }, f, indent=2)
    print("\n[done] saved to outputs/results/iso_fa_frontier.json")


if __name__ == "__main__":
    main()
