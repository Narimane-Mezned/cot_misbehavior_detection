"""
CAN THE DETECTOR BE IMPROVED BY USING THE FEATURES IT ALREADY HAS?

PAMPOS carries eight features per timestep. Five are CLAIMS the vehicle
broadcasts and an attacker controls:

    0 x   1 y   2 vx   3 vy   4 yaw

Three are OBSERVATIONS the ego makes with its own sensors, which a V2X
spoofer cannot forge:

    5 point_count   6 is_camera_visible   7 distance_to_ego

Every statistic built so far -- the paper's sigma(W), and the repaired
two_sided / full_mean / full_max of PROBLEM 7 -- reads only the CLAIM
features. The three observation features, which are precisely the ones that
stay truthful while the kinematics are falsified, have never entered the
detection statistic at all.

That is the whole point of the eight-feature design, and it is unused.

THE TEST. On the 113-scenario injected corpus, score the window of peak
injection under clean and injected trajectories, and compare feature
subsets at a matched 1% benign false-alarm rate:

    kin5     the current baseline -- claims only
    all8     claims and observations
    sensor3  observations only -- the cleanest test of whether the signal
             is there at all

WHY IT MIGHT FAIL, stated in advance. point_count jumps with occlusion and
range, so its benign MAE may be enormous and swamp any attack signal --
exactly what defeated x and y at the 1.28 m noise floor. is_camera_visible
is binary and may be predicted near-perfectly, giving a tiny MAE and
exploding normalised residuals on noise alone. The per-feature table below
is printed so this can be seen rather than guessed at.
"""

import json
import math
import os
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
YAW_IDX = 4
TARGET_FA = 1.0
N_REF = 3000
PLAUSIBLE = ["lateral_drift", "heading_bias", "acceleration"]
CORPUS = os.environ.get("CORPUS", "attack_trajectories_injected_large")

NAMES = ["x", "y", "vx", "vy", "yaw", "point_count", "cam", "dist"]
KIN5 = [0, 1, 2, 3, 4]
SENSOR3 = [5, 6, 7]
ALL8 = list(range(8))
SUBSETS = {"kin5": KIN5, "all8": ALL8, "sensor3": SENSOR3}
ORDER = ["one_sided", "kin5_mean", "kin5_max", "all8_mean", "all8_max",
         "sensor3_mean", "sensor3_max"]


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
        return None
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
    return np.stack([np.array(xs), np.array(ys), np.array(vx), np.array(vy), np.array(yaws),
                     np.array(pc), np.array(cam), np.array(dist)], axis=1).astype(np.float32)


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
    def residual(self, seed, actual):
        s = ((torch.from_numpy(np.ascontiguousarray(seed)).float() - self.m) / self.s)
        pred = dream_rollout(self.net, s.unsqueeze(0).to(self.dev),
                             actual.shape[0]).squeeze(0).cpu().numpy() * self.sd + self.mn
        r = np.abs(pred - actual)
        r[:, YAW_IDX] = np.abs(wrap(pred[:, YAW_IDX] - actual[:, YAW_IDX]))
        return r, np.linalg.norm(pred[:, 2:4], axis=1), np.linalg.norm(actual[:, 2:4], axis=1)


def stats_from(r, sp_p, sp_a, mae):
    d = sp_p - sp_a
    out = {"one_sided": float(np.mean(np.maximum(d, 0.0)))}
    per_feat = (r / mae).mean(axis=0)
    for name, cols in SUBSETS.items():
        out[f"{name}_mean"] = float(np.mean(per_feat[cols]))
        out[f"{name}_max"] = float(np.max(per_feat[cols]))
    return out, per_feat


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = np.load(REPO_ROOT / "data" / "processed" / "feature_stats.npz")
    m = M(REPO_ROOT / cfg["paths"]["checkpoint_dir"] / "pampos_baseline_best.pt",
          cfg, st["mean"], st["std"], dev)
    print(f"[setup] device {dev}; corpus {CORPUS}")

    ds = DeepAccidentBenignDataset(data_root=REPO_ROOT / cfg["data"]["raw_dir"],
                                   seq_len=SEED_LEN + HORIZON)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    _, va = random_split(ds, [len(ds) - vs, vs], generator=g)
    vi = list(va.indices)[: 2 * N_REF]
    half = len(vi) // 2

    acc = np.zeros(8)
    for i in vi[:half]:
        sq = ds.sequences[i]
        r, _, _ = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        acc += r.mean(axis=0)
    mae = (acc / half).astype(np.float32)
    mae[mae < 1e-6] = 1e-6

    print("\n[setup] BENIGN MAE PER FEATURE (how well the model predicts each)")
    print(f"  {'feature':<16}{'MAE':<14}{'role'}")
    print("  " + "-" * 50)
    for k in ALL8:
        role = "CLAIM (forgeable)" if k in KIN5 else "OBSERVATION (truthful)"
        print(f"  {NAMES[k]:<16}{mae[k]:<14.4f}{role}")
    print("  a very small MAE means the model predicts that feature almost")
    print("  perfectly, so its normalised residual explodes on noise alone.\n")

    ref = defaultdict(list)
    for i in vi[half: 2 * half]:
        sq = ds.sequences[i]
        r, a, b = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        s, _ = stats_from(r, a, b, mae)
        for k, v in s.items():
            ref[k].append(v)
    thr = {k: float(np.percentile(np.asarray(v), 100.0 - TARGET_FA)) for k, v in ref.items()}
    print("[setup] thresholds at 1% FA:")
    for k in ORDER:
        print(f"  {k:<16}{thr[k]:.4f}")
    print()

    traj = REPO_ROOT / "data" / CORPUS
    files = sorted(traj.glob("*__attacked.json"))
    print(f"[setup] {len(files)} attacked runs\n")

    sens_cache = {}
    fired = defaultdict(lambda: defaultdict(list))
    feat_clean, feat_inj = [], []
    scen_seen = defaultdict(set)
    n_pairs = 0

    for fi, f in enumerate(files):
        scen, tag = f.name.split("__")[0], f.name.split("__")[1]
        family = tag.replace("inj-", "").rsplit("-f", 1)[0]
        if scen not in sens_cache:
            ld = find_label_dir(REPO_ROOT / cfg["data"]["raw_dir"], scen)
            sens_cache[scen] = sensors(ld) if ld else None
        sens = sens_cache[scen]
        if sens is None:
            continue
        ra = json.load(open(f))
        rc = json.load(open(traj / f"{scen}__clean.json"))
        for tid in commanded(ra):
            A, C = series(ra, tid, sens), series(rc, tid, sens)
            if A is None or C is None:
                continue
            nn = min(len(A), len(C))
            dep = np.abs(A[:nn, 0] - C[:nn, 0]) + np.abs(A[:nn, 1] - C[:nn, 1])
            if not (dep > 1e-4).any():
                continue
            hi = min(nn, len(A) - HORIZON + 1)
            if hi <= SEED_LEN:
                continue
            k = SEED_LEN + int(np.argmax(dep[SEED_LEN:hi]))
            if k + HORIZON > len(A):
                continue
            n_pairs += 1
            scen_seen[family].add(scen)
            ri, pi, ai = m.residual(A[k - SEED_LEN:k], A[k:k + HORIZON])
            rc_, pc_, ac_ = m.residual(C[k - SEED_LEN:k], C[k:k + HORIZON])
            si, pf_i = stats_from(ri, pi, ai, mae)
            sc_, pf_c = stats_from(rc_, pc_, ac_, mae)
            for st_ in ORDER:
                fired[family][st_].append(1 if si[st_] > thr[st_] else 0)
            if family in PLAUSIBLE:
                feat_inj.append(pf_i)
                feat_clean.append(pf_c)
        if (fi + 1) % 200 == 0:
            print(f"  ...{fi + 1}/{len(files)} runs, {n_pairs} pairs", flush=True)

    W = 108
    print(f"\n[info] {n_pairs} agent-attack pairs at the PEAK of the injection\n")
    print("=" * W)
    print(f"DETECTION AT 1% FALSE ALARM — DOES ADDING THE SENSOR FEATURES HELP?")
    print("=" * W)
    print(f"{'family':<16}{'pairs':<8}" + "".join(f"{k:<13}" for k in ORDER))
    print("-" * W)
    for fam in PLAUSIBLE + ["position_jump"]:
        if fam not in fired:
            continue
        n = len(fired[fam][ORDER[0]])
        print(f"{fam:<16}{n:<8}"
              + "".join(f"{100*np.mean(fired[fam][k]):<13.1f}" for k in ORDER))
    pooled = {k: [v for f_ in PLAUSIBLE if f_ in fired for v in fired[f_][k]] for k in ORDER}
    print("-" * W)
    print(f"{'PLAUSIBLE':<16}{len(pooled[ORDER[0]]):<8}"
          + "".join(f"{100*np.mean(pooled[k]):<13.1f}" for k in ORDER))
    print("-" * W)
    base = 100 * np.mean(pooled["kin5_mean"])
    best_k = max(ORDER, key=lambda k: np.mean(pooled[k]))
    best = 100 * np.mean(pooled[best_k])
    print(f"  baseline kin5_mean {base:.1f}%   best {best_k} {best:.1f}%"
          f"   gain {best/base if base else float('nan'):.2f}x")
    print(f"  chance is 1.0% by construction.\n")

    if feat_inj:
        FI = np.array(feat_inj); FC = np.array(feat_clean)
        print("=" * W)
        print("WHICH FEATURE ACTUALLY CARRIES THE SIGNAL  (median normalised residual)")
        print("=" * W)
        print(f"  {'feature':<16}{'clean':<14}{'injected':<14}{'ratio':<12}{'role'}")
        print("  " + "-" * 76)
        for k in ALL8:
            c, i_ = float(np.median(FC[:, k])), float(np.median(FI[:, k]))
            role = "claim" if k in KIN5 else "OBSERVATION"
            print(f"  {NAMES[k]:<16}{c:<14.4f}{i_:<14.4f}"
                  f"{i_/c if c else float('nan'):<12.3f}{role}")
        print("  " + "-" * 76)
        print("  A ratio above 1 means the injection raises that feature's residual.")
        print("  If the OBSERVATION rows show ratios near 1, the sensor features")
        print("  carry no signal here and the idea is dead -- say so plainly.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "feature_sets.json", "w") as fh:
        json.dump({"thresholds": thr, "benign_mae": mae.tolist(), "n_pairs": n_pairs,
                   "fired": {f_: {k: list(map(int, v)) for k, v in d.items()}
                             for f_, d in fired.items()},
                   "feat_median_clean": np.median(np.array(feat_clean), axis=0).tolist()
                   if feat_clean else [],
                   "feat_median_inj": np.median(np.array(feat_inj), axis=0).tolist()
                   if feat_inj else []}, fh, indent=2)
    print("[done] outputs/results/feature_sets.json")


if __name__ == "__main__":
    main()
