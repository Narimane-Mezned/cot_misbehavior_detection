"""
Reference-free compromise indicator  (Problem 3, answering SAC reviewer 1).

VERSION 2, after the 4 December run.

Version 1 tested whether a compromised threshold can be detected from the
residuals alone, with no clean reference. It mostly failed: AUC 0.626, and at
a tolerable 6.8% benign false-alarm rate it recovered only 20% of hidden
detections.

The reason is in the target wrapper. PAMPOSTarget.calibrate() sets TWO things
from the windows it is given:

    self.feature_mae = stacked.mean(dim=(0, 1))        # the yardstick
    self.threshold   = percentile(benign_scores, 99)   # the cutoff

and score_with_breakdown() divides the per-feature errors by feature_mae
before reporting them. So poisoning the calibration set does not only move
the threshold. It also moves the scale the evidence is measured against.
Version 1 compared poisoned residuals to a poisoned yardstick.

This version measures both, side by side:

    NORMALISED  errors / feature_mae, where feature_mae is poisoned.
                What the deployed explanation layer actually reports.
    RAW         errors with no normalisation at all. Depends only on the
                model and the observation, so the attack cannot touch it,
                and it is still reference-free.

Thresholds are swept BY BENIGN PERCENTILE, so every row reads "detection at
X% false alarms" and the two scales are comparable.
"""

import json
import os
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
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}

LIDAR_RANGE_M = 80.0
FRACTION_POISONED = 0.15
N_PROBES = 20
SEEDS = [0, 1, 2]
N_BENIGN_SAMPLE = 3000
TARGET_FP_RATES = [1.0, 2.0, 5.0, 7.86, 10.0, 20.0]

NEAR_CHANNELS = ["yaw", "point_count"]
FAR_CHANNELS = ["yaw", "x", "y"]


def load_all_frames(scenario_type_dir: Path, scenario_name: str) -> list:
    label_dir = scenario_type_dir / "ego_vehicle" / "label" / scenario_name
    frame_files = sorted(label_dir.glob("*.txt"), key=lambda p: get_frame_number(p.name))
    frames = []
    for frame_file in frame_files:
        parsed = parse_label_file(frame_file)
        ego_obj = next((o for o in parsed["objects"] if o["track_id"] == EGO_TRACK_ID), None)
        frames.append({"objects": parsed["objects"], "ego_obj": ego_obj})
    return frames


def build_agent_windows(frames: list, seq_len: int) -> list:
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
            end_frame_idx, _ = chunk[-1]
            feature_window = np.array(
                [agent_feature_vector(obj, frames[fidx]["ego_obj"]) for fidx, obj in chunk],
                dtype=np.float32,
            )
            windows.append({
                "track_id": track_id,
                "end_frame_idx": end_frame_idx,
                "feature_window": feature_window,
            })
    return windows


def indicator_score(feature_window: np.ndarray, feature_errors) -> tuple:
    errors = np.asarray(feature_errors, dtype=np.float64).ravel()
    distance = float(feature_window[-1, IDX["distance_to_ego"]])
    channels = NEAR_CHANNELS if distance <= LIDAR_RANGE_M else FAR_CHANNELS
    best_name, best_val = None, -np.inf
    for name in channels:
        v = float(errors[IDX[name]])
        if v > best_val:
            best_name, best_val = name, v
    return best_val, best_name, distance


def both_scores(target, feature_window):
    saved = target.feature_mae

    _, errs_norm = target.score_with_breakdown(feature_window)
    s_norm, chan_norm, dist = indicator_score(feature_window, errs_norm)

    target.feature_mae = None
    _, errs_raw = target.score_with_breakdown(feature_window)
    s_raw, chan_raw, _ = indicator_score(feature_window, errs_raw)

    target.feature_mae = saved
    return (s_norm, chan_norm), (s_raw, chan_raw), dist


def sweep_by_fp(pos: np.ndarray, neg: np.ndarray, label: str) -> list:
    print(f"\n  {label}:  {pos.size} positives, {neg.size} negatives")
    print(f"    {'target FP %':<14}{'cutoff':<12}{'detected':<14}{'detection %':<14}{'actual FP %':<12}")
    print("    " + "-" * 64)
    rows = []
    if neg.size == 0 or pos.size == 0:
        print("    (not enough data)")
        return rows
    for fp in TARGET_FP_RATES:
        cutoff = float(np.percentile(neg, 100.0 - fp))
        d = int((pos >= cutoff).sum())
        dr = 100.0 * d / pos.size
        actual = 100.0 * float((neg >= cutoff).mean())
        print(f"    {fp:<14.2f}{cutoff:<12.4f}{d:>3}/{pos.size:<10}{dr:<14.1f}{actual:<12.2f}")
        rows.append({"target_fp": fp, "cutoff": cutoff, "detected": d,
                     "n_positives": int(pos.size), "detection_rate": dr,
                     "actual_fp": actual})
    return rows


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, allv.size + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[:pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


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

    print("[setup] loading checkpoint with canonical calibration...")
    target = load_pampos_target_with_canonical_calibration(REPO_ROOT, model_config)
    clean_threshold = target.threshold
    clean_feature_mae = target.feature_mae.clone()
    print(f"[setup] canonical threshold = {clean_threshold:.4f}")

    print("[setup] collecting benign windows...")
    all_windows = []
    for scenario_type_dir in sorted(data_root.glob("*_normal")):
        for scenario_name in list_scenarios(scenario_type_dir):
            frames = load_all_frames(scenario_type_dir, scenario_name)
            for w in build_agent_windows(frames, seq_len):
                w["scenario_name"] = scenario_name
                all_windows.append(w)
    print(f"[setup] {len(all_windows)} windows")

    canonical_dataset = DeepAccidentBenignDataset(data_root=data_root, seq_len=seq_len)
    gen = torch.Generator().manual_seed(config["training"]["seed"])
    val_size = max(1, int(len(canonical_dataset) * config["training"]["val_fraction"]))
    train_subset, _ = random_split(
        canonical_dataset, [len(canonical_dataset) - val_size, val_size], generator=gen
    )
    calibration_windows = [canonical_dataset.sequences[i] for i in train_subset.indices][:300]

    print("[setup] scoring all windows under the canonical calibration...")
    for w in all_windows:
        w["clean_score"] = target.raw_score(w["feature_window"])

    flagged = sorted([w for w in all_windows if w["clean_score"] > clean_threshold],
                     key=lambda w: w["clean_score"], reverse=True)
    # Probe selection is now an experiment variable. The AUC 0.989 of 4 Dec
    # was measured on the TOP-20 flagged windows -- the easiest cases on the
    # detector. PROBLEM 5 later showed that same slice saturating a utility
    # column at 100% for every option, so it cannot be assumed to
    # discriminate here either. Run all three arms and compare.
    SELECT = os.environ.get("PROBE_SELECT", "top")
    N_P = int(os.environ.get("N_PROBES", N_PROBES))
    PSEED = int(os.environ.get("PROBE_SEED", "7"))
    if SELECT == "random":
        _pr = np.random.default_rng(PSEED)
        _ix = _pr.choice(len(flagged), size=min(N_P, len(flagged)), replace=False)
        probes = [flagged[i] for i in sorted(_ix)]
    else:
        probes = flagged[:min(N_P, len(flagged))]
    _ps = [w["clean_score"] for w in probes]
    _fs = [w["clean_score"] for w in flagged]
    print(f"[setup] {len(flagged)} genuinely flagged; "
          f"selection={SELECT}, n={len(probes)}, probe_seed={PSEED}")
    print(f"[setup] probe clean_score   min {min(_ps):.3f}  "
          f"median {float(np.median(_ps)):.3f}  max {max(_ps):.3f}")
    print(f"[setup] ALL flagged         min {min(_fs):.3f}  "
          f"median {float(np.median(_fs)):.3f}  max {max(_fs):.3f}")
    print(f"[setup] if the two median rows differ a lot, the probe set is "
          f"not representative")

    rng = np.random.default_rng(0)
    unflagged = [w for w in all_windows if w["clean_score"] <= clean_threshold]
    negatives = [unflagged[i] for i in rng.choice(len(unflagged),
                                                  size=min(N_BENIGN_SAMPLE, len(unflagged)),
                                                  replace=False)]
    print(f"[setup] {len(negatives)} benign windows sampled as negatives")

    hidden = []
    mae_shift = []
    for seed in SEEDS:
        for probe in probes:
            trig = probe["feature_window"].mean(axis=0)
            atk = create_backdoor_attack(
                trigger_pattern=dict(zip(FEATURE_NAMES, trig.tolist())),
                fraction_poisoned=FRACTION_POISONED)
            poisoned = atk.poison(calibration_windows, seed=seed)

            target.feature_mae = None
            target.calibrate(poisoned)
            if target.raw_score(probe["feature_window"]) > target.threshold:
                continue

            shift = (target.feature_mae / clean_feature_mae).cpu().numpy()
            mae_shift.append(shift)

            (sn, cn), (sr, cr), dist = both_scores(target, probe["feature_window"])
            hidden.append({"seed": seed, "track_id": probe["track_id"],
                           "scenario": probe["scenario_name"], "distance": dist,
                           "norm_score": sn, "norm_channel": cn,
                           "raw_score": sr, "raw_channel": cr,
                           "threshold_shift": float(target.threshold / clean_threshold)})

    target.feature_mae = clean_feature_mae
    target.threshold = clean_threshold
    print(f"\n[positives] {len(hidden)} hidden detections across {len(SEEDS)} seeds")

    neg_rows = []
    for w in negatives:
        (sn, cn), (sr, cr), dist = both_scores(target, w["feature_window"])
        neg_rows.append({"norm_score": sn, "raw_score": sr, "distance": dist,
                         "norm_channel": cn, "raw_channel": cr})

    print("\n" + "=" * 72)
    print("WHAT THE ATTACK MOVES  (poisoned value / clean value, mean over runs)")
    print("=" * 72)
    if mae_shift:
        m = np.mean(np.stack(mae_shift), axis=0)
        for name, v in zip(FEATURE_NAMES, m):
            print(f"   feature_mae[{name:<18}] x{v:.3f}")
    tshift = np.mean([h["threshold_shift"] for h in hidden]) if hidden else float("nan")
    print(f"   threshold                     x{tshift:.3f}")
    print("\n   A yardstick that moves with the attack cannot be trusted as evidence.")

    results = {}
    for key, label in (("norm_score", "NORMALISED residuals (what the vehicle reports today)"),
                       ("raw_score", "RAW residuals (immune to the poisoned yardstick)")):
        print("\n" + "=" * 72)
        print(label)
        print("=" * 72)
        pos = np.array([h[key] for h in hidden])
        neg = np.array([n[key] for n in neg_rows])
        rows = sweep_by_fp(pos, neg, "all ranges")
        a = auc(pos, neg)
        print(f"\n    AUC = {a:.3f}      (0.5 carries no information)")

        by_range = {}
        for rl, keep in (("near", lambda d: d <= LIDAR_RANGE_M),
                         ("far", lambda d: d > LIDAR_RANGE_M)):
            p = np.array([h[key] for h in hidden if keep(h["distance"])])
            n = np.array([x[key] for x in neg_rows if keep(x["distance"])])
            by_range[rl] = {"rows": sweep_by_fp(p, n, f"{rl} only"), "auc": auc(p, n)}
            print(f"\n    AUC ({rl}) = {by_range[rl]['auc']:.3f}")

        results[key] = {"rows": rows, "auc": a, "by_range": by_range}

    chan = {}
    for h in hidden:
        chan[h["raw_channel"]] = chan.get(h["raw_channel"], 0) + 1
    print(f"\n  dominant RAW channel on hidden detections: {chan}")

    out_dir = REPO_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    _tag = f"{SELECT}{len(probes)}" + (f"_s{PSEED}" if SELECT == "random" else "")
    with open(out_dir / f"threshold_suspect_{_tag}.json", "w") as f:
        json.dump({
            "clean_threshold": clean_threshold,
            "fraction_poisoned": FRACTION_POISONED,
            "seeds": SEEDS,
            "n_probes": len(probes),
            "probe_selection": SELECT,
            "probe_seed": PSEED,
            "probe_clean_scores": [float(w["clean_score"]) for w in probes],
            "n_benign_sampled": len(negatives),
            "lidar_range_m": LIDAR_RANGE_M,
            "near_channels": NEAR_CHANNELS,
            "far_channels": FAR_CHANNELS,
            "feature_mae_shift": (np.mean(np.stack(mae_shift), axis=0).tolist()
                                  if mae_shift else None),
            "feature_names": FEATURE_NAMES,
            "results": results,
            "hidden_detections": hidden,
        }, f, indent=2, default=str)
    print("\n[done] saved to outputs/results/threshold_suspect.json")


if __name__ == "__main__":
    main()
