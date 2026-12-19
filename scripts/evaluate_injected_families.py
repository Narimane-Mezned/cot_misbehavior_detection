"""
Problem 7 -- are non-motion-suppressing attacks detectable, and is the blind
spot the PREDICTOR or the TEST STATISTIC?

The paper's statistic is

    sigma(W) = mean( max( ||v_hat|| - ||v||, 0 ) )

It reads two of the eight features and only one sign. It therefore cannot, by
construction, respond to an attack that makes a vehicle appear faster. This
script asks whether that is a limit of PAMPOS or only of the statistic placed
on top of it, by scoring the SAME windows with the SAME model under three
statistics, each given its own threshold at a matched 1% window false-alarm
rate on held-out benign data:

    one_sided   mean( max(||v_hat|| - ||v||, 0) )            [the paper]
    two_sided   mean( | ||v_hat|| - ||v|| | )
    full_mean   mean over horizon and over the five kinematic features of
                |residual| / benign-MAE(feature)

Scale discipline (the defect found in Problem 3): the per-feature MAE used by
full_mean/full_max is fitted on one half of the held-out benign windows, the
thresholds are fitted on the OTHER half. No attacked data touches either.

Reported per attack family, with position_jump kept separate: its injection is
400 m/s^2 by construction and is not a physically plausible trajectory.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import random_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.model.pampos import PAMPOS
from src.model.dreaming import dream_rollout
from src.data_pipeline.deepaccident_loader import (
    DeepAccidentBenignDataset, parse_label_file, get_frame_number, EGO_TRACK_ID,
)

SEED_LEN = 10
HORIZON = 3
KIN = [0, 1, 2, 3, 4]          # x, y, vx, vy, yaw
YAW_IDX = 4
TARGET_FA = 1.0                # percent, window level
N_REF = 3000
PLAUSIBLE = ["lateral_drift", "heading_bias", "acceleration"]


def commanded(run):
    bh = ((run.get("attack_record") or {}).get("metadata") or {}).get("enforced_behaviour") or {}
    return [str(t) for t in bh.get("track_ids", []) if str(t) != "-1"]


def find_label_dir(root, scenario):
    for d in sorted(Path(root).glob("*_normal")):
        c = d / "ego_vehicle" / "label" / scenario
        if c.is_dir():
            return c
    return None


def sensors(label_dir):
    out = []
    for f in sorted(label_dir.glob("*.txt"), key=lambda p: get_frame_number(p.name)):
        p = parse_label_file(f)
        ego = next((o for o in p["objects"] if o["track_id"] == EGO_TRACK_ID), None)
        out.append({"ego": ego, "objects": {str(o["track_id"]): o for o in p["objects"]}})
    return out


def series(run, tid, sens):
    dt = run["fixed_delta_seconds"]
    xs, ys, yaws, idx = [], [], [], []
    for i, fr in enumerate(run["trajectory"]):
        a = fr["agents"].get(tid)
        if a is None:
            continue
        idx.append(i); xs.append(a["x"]); ys.append(a["y"]); yaws.append(math.radians(a["yaw_deg"]))
    if len(xs) < 2:
        return None, None
    vx, vy = [0.0], [0.0]
    for i in range(1, len(xs)):
        vx.append((xs[i] - xs[i - 1]) / dt); vy.append((ys[i] - ys[i - 1]) / dt)
    pc, cam, dist = [], [], []
    for k, i in enumerate(idx):
        r = sens[i] if i < len(sens) else None
        o = r["objects"].get(tid) if r else None
        e = r["ego"] if r else None
        pc.append(float(o["point_count"]) if o else 0.0)
        cam.append(1.0 if (o and o["is_camera_visible"]) else 0.0)
        dist.append(math.dist((xs[k], ys[k]), (e["x"], e["y"])) if e else 0.0)
    arr = np.stack([np.array(xs), np.array(ys), np.array(vx), np.array(vy), np.array(yaws),
                    np.array(pc), np.array(cam), np.array(dist)], axis=1).astype(np.float32)
    return arr, idx


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


class M:
    def __init__(self, ck, cfg, mean, std, dev):
        self.dev = dev
        self.mn, self.sd = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.m = torch.as_tensor(mean, dtype=torch.float32)
        self.s = torch.as_tensor(std, dtype=torch.float32)
        self.net = PAMPOS(input_dim=cfg["model"]["input_dim"], d_model=cfg["model"]["d_model"],
                          nhead=cfg["model"]["nhead"], num_layers=cfg["model"]["num_layers"],
                          dim_feedforward=cfg["model"]["dim_feedforward"],
                          dropout=cfg["model"]["dropout"]).to(dev)
        self.net.load_state_dict(
            torch.load(ck, map_location=dev, weights_only=False)["model_state_dict"])
        self.net.eval()

    @torch.no_grad()
    def predict(self, seed, n):
        s = ((torch.from_numpy(np.ascontiguousarray(seed)).float() - self.m) / self.s)
        s = s.unsqueeze(0).to(self.dev)
        return dream_rollout(self.net, s, n).squeeze(0).cpu().numpy() * self.sd + self.mn

    def residual(self, seed, actual):
        """|predicted - actual| per horizon step and feature, yaw wrapped."""
        pred = self.predict(seed, actual.shape[0])
        r = np.abs(pred - actual)
        r[:, YAW_IDX] = np.abs(wrap(pred[:, YAW_IDX] - actual[:, YAW_IDX]))
        sp_p = np.linalg.norm(pred[:, 2:4], axis=1)
        sp_a = np.linalg.norm(actual[:, 2:4], axis=1)
        return r, sp_p, sp_a


def stats_from(r, sp_p, sp_a, feat_mae):
    """full_max tests defect (c): averaging over K features dilutes a
    single-feature attack K-fold, so take the max over features instead."""
    d = sp_p - sp_a
    nrm = r[:, KIN] / feat_mae[KIN]
    return {
        "one_sided": float(np.mean(np.maximum(d, 0.0))),
        "two_sided": float(np.mean(np.abs(d))),
        "full_mean": float(np.mean(nrm)),
        "full_max": float(np.max(nrm.mean(axis=0))),
    }


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = np.load(REPO_ROOT / "data" / "processed" / "feature_stats.npz")
    m = M(REPO_ROOT / cfg["paths"]["checkpoint_dir"] / "pampos_baseline_best.pt",
          cfg, st["mean"], st["std"], dev)
    print(f"[setup] device {dev}")

    ds = DeepAccidentBenignDataset(data_root=REPO_ROOT / cfg["data"]["raw_dir"],
                                   seq_len=SEED_LEN + HORIZON)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    _, va = random_split(ds, [len(ds) - vs, vs], generator=g)
    vi = list(va.indices)[: 2 * N_REF]
    half = len(vi) // 2
    fit_idx, thr_idx = vi[:half], vi[half: 2 * half]
    print(f"[setup] {len(fit_idx)} benign windows to fit the scale, "
          f"{len(thr_idx)} disjoint windows to fit thresholds")

    # --- per-feature benign MAE, fitted on the first half only -------------
    acc = np.zeros(8, dtype=np.float64)
    for i in fit_idx:
        sq = ds.sequences[i]
        r, _, _ = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        acc += r.mean(axis=0)
    feat_mae = (acc / max(1, len(fit_idx))).astype(np.float32)
    feat_mae[feat_mae < 1e-6] = 1e-6
    names = ["x", "y", "vx", "vy", "yaw", "point_count", "cam", "dist"]
    print("[setup] benign MAE: " + "  ".join(
        f"{names[k]}={feat_mae[k]:.3f}" for k in KIN))

    # --- thresholds on the disjoint half ----------------------------------
    ref = defaultdict(list)
    for i in thr_idx:
        sq = ds.sequences[i]
        r, sp_p, sp_a = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        for k, v in stats_from(r, sp_p, sp_a, feat_mae).items():
            ref[k].append(v)
    thr = {k: float(np.percentile(np.asarray(v), 100.0 - TARGET_FA)) for k, v in ref.items()}
    print(f"[setup] thresholds at {TARGET_FA}% window false alarm: "
          + "  ".join(f"{k}={thr[k]:.4f}" for k in thr) + "\n")

    # --- evaluate the injected corpus -------------------------------------
    traj = REPO_ROOT / "data" / "attack_trajectories_injected"
    if not traj.is_dir():
        print(f"[error] {traj} not found -- run generate_injected_attacks.py first")
        return 1

    oracle = defaultdict(lambda: defaultdict(list))   # family -> stat -> [0/1]
    peak = defaultdict(lambda: defaultdict(list))
    cont = defaultdict(lambda: defaultdict(list))
    lat = defaultdict(lambda: defaultdict(list))
    clean_fa = defaultdict(list)                      # stat -> [0/1] per clean sequence
    seen_clean = set()
    n_pairs = 0
    missed_agent = 0

    for f in sorted(traj.glob("*__attacked.json")):
        scen = f.name.split("__")[0]
        tag = f.name.split("__")[1]
        family = tag.replace("inj-", "").rsplit("-f", 1)[0]
        ld = find_label_dir(REPO_ROOT / cfg["data"]["raw_dir"], scen)
        if ld is None:
            continue
        sens = sensors(ld)
        ra = json.load(open(f))
        rc = json.load(open(traj / f"{scen}__clean.json"))

        for tid in commanded(ra):
            A, idxA = series(ra, tid, sens)
            C, idxC = series(rc, tid, sens)
            if A is None or C is None:
                continue
            # Per-agent onset, derived rather than trusted: the first index at
            # which the injected path departs from the clean one. Self-checking
            # -- no departure means the injection missed this agent.
            nn = min(len(A), len(C))
            dep = np.abs(A[:nn, 0] - C[:nn, 0]) + np.abs(A[:nn, 1] - C[:nn, 1])
            nz = np.nonzero(dep > 1e-4)[0]
            if len(nz) == 0:
                missed_agent += 1
                continue
            k0 = int(nz[0])
            if k0 < SEED_LEN or k0 + HORIZON > len(A):
                continue
            n_pairs += 1

            r, sp_p, sp_a = m.residual(A[k0 - SEED_LEN:k0], A[k0:k0 + HORIZON])
            s_at = stats_from(r, sp_p, sp_a, feat_mae)
            for k in thr:
                oracle[family][k].append(1 if s_at[k] > thr[k] else 0)

            # The injection ramps, so its first frame carries almost no signal.
            # Score the frame of MAXIMUM departure as well: that is the attack
            # fully developed, and it is the fair test for a ramped attack.
            hi = min(nn, len(A) - HORIZON + 1)
            kpk = (SEED_LEN + int(np.argmax(dep[SEED_LEN:hi]))) if hi > SEED_LEN else -1
            if kpk >= SEED_LEN:
                rp, pp, ap = m.residual(A[kpk - SEED_LEN:kpk], A[kpk:kpk + HORIZON])
                s_pk = stats_from(rp, pp, ap, feat_mae)
                for k in thr:
                    peak[family][k].append(1 if s_pk[k] > thr[k] else 0)

            # continuous scan from the onset to the end of the agent's track
            first = {k: None for k in thr}
            for k1 in range(k0, len(A) - HORIZON + 1):
                if k1 < SEED_LEN:
                    continue
                r2, p2, a2 = m.residual(A[k1 - SEED_LEN:k1], A[k1:k1 + HORIZON])
                s2 = stats_from(r2, p2, a2, feat_mae)
                for k in thr:
                    if first[k] is None and s2[k] > thr[k]:
                        first[k] = k1 - k0
            for k in thr:
                cont[family][k].append(0 if first[k] is None else 1)
                if first[k] is not None:
                    lat[family][k].append(first[k])

            # per-sequence false alarm on the matching CLEAN track, once
            # Window-MATCHED: the clean track is scanned over the SAME range
            # [k0, end] as the attacked scan, so the two have equal numbers of
            # chances to fire. Keyed on k0 because the range differs per run.
            key = (scen, tid, k0)
            if key not in seen_clean:
                seen_clean.add(key)
                fired = {k: False for k in thr}
                for k1 in range(max(k0, SEED_LEN), len(C) - HORIZON + 1):
                    r3, p3, a3 = m.residual(C[k1 - SEED_LEN:k1], C[k1:k1 + HORIZON])
                    s3 = stats_from(r3, p3, a3, feat_mae)
                    for k in thr:
                        if s3[k] > thr[k]:
                            fired[k] = True
                for k in thr:
                    clean_fa[k].append(1 if fired[k] else 0)

    order = ["one_sided", "two_sided", "full_mean", "full_max"]
    W = 100

    def pct(v):
        return f"{100.0 * np.mean(v):.1f}%" if len(v) else "n/a"

    def table(title, data, extra=None):
        print("=" * W)
        print(title)
        print("=" * W)
        print(f"{'family':<16}{'n':<6}" + "".join(f"{k:<14}" for k in order))
        print("-" * W)
        for fam in PLAUSIBLE + ["position_jump"]:
            if fam not in data:
                continue
            nn = len(data[fam][order[0]])
            print(f"{fam:<16}{nn:<6}" + "".join(f"{pct(data[fam][k]):<14}" for k in order))
        pooled = {k: [v for fm in PLAUSIBLE if fm in data for v in data[fm][k]] for k in order}
        print("-" * W)
        print(f"{'PLAUSIBLE':<16}{len(pooled[order[0]]):<6}"
              + "".join(f"{pct(pooled[k]):<14}" for k in order))
        if extra:
            print(extra)
        print()

    print(f"[info] {n_pairs} agent-attack pairs, {missed_agent} agents unaffected, "
          f"all statistics at {TARGET_FA}% window false alarm\n")

    table("DETECTION AT THE FIRST FRAME OF THE INJECTION  (unfair to a ramp: "
          "see 7.5)", oracle)
    table("DETECTION AT THE PEAK OF THE INJECTION  (the fair test for a ramp)",
          peak)
    table("CONTINUOUS MONITORING, onset to end of track", cont,
          extra=f"{'clean, SAME range':<16}{len(clean_fa[order[0]]):<6}"
                + "".join(f"{pct(clean_fa[k]):<14}" for k in order)
                + "\n  The clean row is now WINDOW-MATCHED to the attacked scans.\n"
                  "  A family only beats chance if it clears that row.")

    print("=" * W)
    print("MEDIAN FRAMES FROM FIRST INJECTED FRAME TO FIRST ALARM (0.1 s per frame)")
    print("=" * W)
    print(f"{'family':<16}" + "".join(f"{k:<14}" for k in order))
    print("-" * W)
    for fam in PLAUSIBLE + ["position_jump"]:
        if fam not in lat:
            continue
        cells = [(f"{np.median(lat[fam][k]):.0f}" if len(lat[fam][k]) else "-")
                 for k in order]
        print(f"{fam:<16}" + "".join(f"{c:<14}" for c in cells))
    print()

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "injected_families.json", "w") as fh:
        json.dump({"thresholds": thr, "feat_mae": feat_mae.tolist(),
                   "target_fa_pct": TARGET_FA, "n_pairs": n_pairs,
                   "oracle": {f: {k: list(map(int, v)) for k, v in d.items()}
                              for f, d in oracle.items()},
                   "peak": {f: {k: list(map(int, v)) for k, v in d.items()}
                            for f, d in peak.items()},
                   "continuous": {f: {k: list(map(int, v)) for k, v in d.items()}
                                  for f, d in cont.items()},
                   "latency": {f: {k: list(map(int, v)) for k, v in d.items()}
                               for f, d in lat.items()},
                   "clean_sequence_fa": {k: list(map(int, v)) for k, v in clean_fa.items()}},
                  fh, indent=2)
    print("[done] outputs/results/injected_families.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
