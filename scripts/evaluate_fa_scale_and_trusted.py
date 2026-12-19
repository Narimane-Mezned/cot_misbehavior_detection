"""
Problem 5 — the false-alarm cost, and the trusted-calibration baseline.
Plus a diagnostic for the scale mismatch found in evaluate_iterated_filter.py.

PART 1 — IS THE PAPER'S FALSE-ALARM RATE MEASURED ON THE RIGHT SCALE?

    evaluate_iterated_filter.py, lines 186-208:

        clean_thr = est_percentile(score_all(target, calib))   # feature_mae <- UNFILTERED
        sc = np.asarray([target.raw_score(w) for w in all_windows])   # scored on that scale
        ...
        thr_clean = est_median_mad(score_all(target, cleaned), k_ref)  # feature_mae <- FILTERED
        fas.append(100.0 * float((sc > thr_clean).mean()))             # scale A vs scale B

    score_all() calls target.calibrate(), which resets feature_mae from the
    windows it is given. score_with_breakdown and raw_score then divide the
    per-feature errors by it. So `sc` is on the unfiltered scale while
    thr_clean is on the filtered one, and the comparison on the last line
    mixes them.

    Filtering replaces outlier timesteps with the window median, so the model
    reconstructs the calibration windows better, so feature_mae falls, so
    normalised scores rise and the threshold rises with them. Comparing
    low-scale scores against a high-scale threshold produces too few
    exceedances. The prediction is that the reported false-alarm rate is too
    LOW.

    This part measures the same configuration both ways and prints the gap.
    If the two agree, there is no bug and my frontier numbers are the ones to
    doubt. Whichever way it lands, it must be settled before any false-alarm
    figure is published.

PART 2 — WHY NOT JUST USE A SMALL TRUSTED CALIBRATION SET?

    Reviewer 2: "the paper does not discuss whether that is acceptable in
    practice or compare it to simply using a small trusted calibration set."

    The honest answer has to be measured, not argued. A trusted set is immune
    to poisoning by construction, so its attack success is zero and the only
    question is what it costs. Section 4.4 already says independent
    recalibration "produces materially different thresholds from identical
    data", and Section 6.1 says a 99th percentile of few values is set by its
    top one or two. This part quantifies that: for n = 30, 50, 100, 300 it
    reports the spread of the threshold across draws, the false-alarm rate,
    and the utility — so the trusted baseline can be compared on the same
    frontier as everything else.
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

Z_LOCAL = 1.5
CALIBRATION_SIZE = 300
SEEDS = [0, 1, 2]
N_FA_SAMPLE = 20000
TRUSTED_SIZES = [30, 50, 100, 300]
N_TRUSTED_DRAWS = 15
N_PROBES = 20


def est_percentile(scores, pct=99.0, **kw):
    return float(np.percentile(scores, pct))


def est_median_mad(scores, k=3.0, **kw):
    s = np.asarray(scores)
    med = np.median(s)
    mad = np.median(np.abs(s - med))
    return float(med + k * 1.4826 * mad)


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
    print(f"[setup] {len(all_windows)} windows, seq_len {seq_len}")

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
    print(f"[setup] {len(fa_windows)} windows for the false-alarm estimate")

    # =================================================================
    # PART 1 -- the scale diagnostic
    # =================================================================
    print("\n" + "=" * 86)
    print("PART 1 -- FALSE ALARMS MEASURED ON THE WRONG SCALE?")
    print("=" * 86)
    print("  'paper'      scores cached under the UNFILTERED feature_mae,")
    print("               compared against a threshold from the FILTERED one")
    print("  'consistent' scores and threshold both under the FILTERED one\n")
    print(f"{'passes':<10}{'threshold':<14}{'paper FA %':<16}{'consistent FA %':<18}{'ratio':<8}")
    print("-" * 86)

    part1 = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_windows), size=min(CALIBRATION_SIZE, len(train_windows)),
                         replace=False)
        calib = [np.asarray(train_windows[i], dtype=np.float32) for i in idx]

        base_scores = score_all(target, calib)          # feature_mae <- unfiltered
        k_ref = fit_k_for_parity(base_scores, est_percentile(base_scores))
        sc_unfiltered = np.array([target.raw_score(w) for w in fa_windows])

        for passes in (0, 1, 2):
            base = apply_filter(calib, passes) if passes else calib
            cal_scores = score_all(target, base)        # feature_mae <- filtered
            thr = est_median_mad(cal_scores, k_ref)
            sc_consistent = np.array([target.raw_score(w) for w in fa_windows])

            fa_paper = 100.0 * float((sc_unfiltered > thr).mean())
            fa_consistent = 100.0 * float((sc_consistent > thr).mean())
            ratio = fa_consistent / fa_paper if fa_paper > 0 else float("inf")
            print(f"seed {seed}, x{passes}   {thr:<14.4f}{fa_paper:<16.2f}"
                  f"{fa_consistent:<18.2f}{ratio:<8.2f}")
            part1.append({"seed": seed, "passes": passes, "threshold": thr,
                          "fa_paper_scale": fa_paper, "fa_consistent": fa_consistent,
                          "ratio": ratio})
    print("-" * 86)
    print("  If the ratio is near 1.00 there is no scale bug and my frontier numbers")
    print("  are the ones to doubt. If it is well above 1.00, the paper's false-alarm")
    print("  column understates the cost and Table 1 and Table 2 need recomputing.")

    # =================================================================
    # PART 2 -- the trusted small calibration set
    # =================================================================
    print("\n" + "=" * 86)
    print("PART 2 -- TRUSTED CALIBRATION SET: immune to poisoning, but what does it cost?")
    print("=" * 86)
    print(f"  {N_TRUSTED_DRAWS} independent draws per size, clean data only, no attack.\n")
    print(f"{'n':<8}{'threshold mean':<18}{'sd':<10}{'CV':<10}"
          f"{'FA % mean':<14}{'FA % range':<20}{'utility %':<10}")
    print("-" * 86)

    # probes for utility, under the canonical calibration
    target_canon = load_pampos_target_with_canonical_calibration(REPO_ROOT, model_config)
    canon_thr = target_canon.threshold
    canon_scores = [target_canon.raw_score(w) for w in all_windows]
    flagged = sorted([(w, s) for w, s in zip(all_windows, canon_scores) if s > canon_thr],
                     key=lambda p: p[1], reverse=True)
    probes = [w for w, _ in flagged[:min(N_PROBES, len(flagged))]]
    print(f"  (utility probes: top {len(probes)} of {len(flagged)} flagged "
          f"under the canonical calibration)\n")

    part2 = []
    for n in TRUSTED_SIZES:
        ths, fas, utils = [], [], []
        for d in range(N_TRUSTED_DRAWS):
            rng = np.random.default_rng(1000 + d)
            idx = rng.choice(len(train_windows), size=min(n, len(train_windows)), replace=False)
            trusted = [np.asarray(train_windows[i], dtype=np.float32) for i in idx]

            scores = score_all(target, trusted)          # feature_mae <- this trusted set
            thr = est_percentile(scores)
            ths.append(thr)
            fa_scores = np.array([target.raw_score(w) for w in fa_windows])
            fas.append(100.0 * float((fa_scores > thr).mean()))
            p_scores = np.array([target.raw_score(p) for p in probes])
            utils.append(100.0 * float((p_scores > thr).mean()))

        ths = np.array(ths); fas = np.array(fas); utils = np.array(utils)
        cv = ths.std() / ths.mean() if ths.mean() else float("nan")
        print(f"{n:<8}{ths.mean():<18.4f}{ths.std():<10.4f}{cv:<10.4f}"
              f"{fas.mean():<14.2f}{f'{fas.min():.2f} - {fas.max():.2f}':<20}{utils.mean():<10.1f}")
        part2.append({"n": n, "threshold_mean": float(ths.mean()),
                      "threshold_sd": float(ths.std()), "cv": float(cv),
                      "fa_mean": float(fas.mean()), "fa_min": float(fas.min()),
                      "fa_max": float(fas.max()), "utility_mean": float(utils.mean()),
                      "thresholds": ths.tolist(), "fas": fas.tolist()})
    print("-" * 86)
    print("  Attack success for every row above is 0% by construction: the set is clean.")
    print("  The question is whether the variance costs more than the filter's false")
    print("  alarms do. Compare the FA range column against the frontier from Problem 4.")

    # =================================================================
    # deployment arithmetic
    # =================================================================
    print("\n" + "=" * 86)
    print("WHAT A FALSE-ALARM RATE MEANS PER VEHICLE")
    print("=" * 86)
    print(f"  A window is {seq_len} frames. At F frames per second a vehicle produces")
    print(f"  3600 * F / {seq_len} windows per hour of driving.")
    print("  F = 10 is CONFIRMED: fixed_delta_seconds is 0.1 in every trajectory")
    print("  file. The 2 and 5 fps rows are there only to show the scaling.\n")
    for F in (2, 5, 10):
        wph = 3600.0 * F / seq_len
        print(f"   at {F:>2} fps -> {wph:8.0f} windows/hour:")
        for fa in (1.19, 3.72, 7.86, 27.31):
            print(f"        FA {fa:5.2f}%  ->  {wph * fa / 100:8.0f} alerts per vehicle-hour")
        print()

    out_dir = REPO_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "fa_scale_and_trusted.json", "w") as f:
        json.dump({"seq_len": seq_len, "n_fa_sample": len(fa_windows),
                   "seeds": SEEDS, "trusted_sizes": TRUSTED_SIZES,
                   "n_trusted_draws": N_TRUSTED_DRAWS,
                   "scale_diagnostic": part1, "trusted_baseline": part2}, f, indent=2)
    print("[done] saved to outputs/results/fa_scale_and_trusted.json")


if __name__ == "__main__":
    main()
