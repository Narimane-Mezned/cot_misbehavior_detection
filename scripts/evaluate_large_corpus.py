"""
PROBLEM 8 + PROBLEM 7 — does the resolution-floor result hold on 114
scenarios instead of 5?

The full Problem 7 evaluation runs a continuous scan: ~80 model rollouts per
agent-attack pair, which across ~2700 pairs is hours. The decisive question
needs only two rollouts per pair: score the window of PEAK injection under
the clean trajectory and under the injected one, paired, and ask

   (a) how far does the injection move each statistic, and
   (b) does it cross a threshold set at 1% benign false alarm?

Statistics and scale discipline are identical to evaluate_injected_families.py:
feature MAE fitted on one half of the held-out benign windows, thresholds on
the other, no attacked data in either.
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
KIN = [0, 1, 2, 3, 4]
YAW_IDX = 4
TARGET_FA = 1.0
N_REF = 3000
PLAUSIBLE = ["lateral_drift", "heading_bias", "acceleration"]
ORDER = ["one_sided", "two_sided", "full_mean", "full_max"]
CORPUS = os.environ.get("CORPUS", "attack_trajectories_injected_large")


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
    nrm = r[:, KIN] / mae[KIN]
    return {"one_sided": float(np.mean(np.maximum(d, 0.0))),
            "two_sided": float(np.mean(np.abs(d))),
            "full_mean": float(np.mean(nrm)),
            "full_max": float(np.max(nrm.mean(axis=0)))}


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
    ref = defaultdict(list)
    for i in vi[half: 2 * half]:
        sq = ds.sequences[i]
        r, a, b = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        for k, v in stats_from(r, a, b, mae).items():
            ref[k].append(v)
    thr = {k: float(np.percentile(np.asarray(v), 100.0 - TARGET_FA)) for k, v in ref.items()}
    print("[setup] thresholds at 1% FA: " + "  ".join(f"{k}={thr[k]:.4f}" for k in ORDER) + "\n")

    traj = REPO_ROOT / "data" / CORPUS
    files = sorted(traj.glob("*__attacked.json"))
    print(f"[setup] {len(files)} attacked runs\n")

    sens_cache = {}
    fired = defaultdict(lambda: defaultdict(list))
    delta = defaultdict(lambda: defaultdict(list))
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
            si, sc = stats_from(ri, pi, ai, mae), stats_from(rc_, pc_, ac_, mae)
            for st_ in ORDER:
                fired[family][st_].append(1 if si[st_] > thr[st_] else 0)
                delta[family][st_].append(si[st_] - sc[st_])
        if (fi + 1) % 200 == 0:
            print(f"  ...{fi + 1}/{len(files)} runs, {n_pairs} pairs", flush=True)

    W = 96
    print(f"\n[info] {n_pairs} agent-attack pairs at the PEAK of the injection, "
          f"all statistics at {TARGET_FA}% window false alarm\n")
    print("=" * W)
    print("DETECTION AT THE PEAK OF THE INJECTION, LARGE CORPUS")
    print("=" * W)
    print(f"{'family':<16}{'pairs':<8}{'scen':<7}" + "".join(f"{k:<14}" for k in ORDER))
    print("-" * W)
    for fam in PLAUSIBLE + ["position_jump"]:
        if fam not in fired:
            continue
        n = len(fired[fam][ORDER[0]])
        print(f"{fam:<16}{n:<8}{len(scen_seen[fam]):<7}"
              + "".join(f"{100*np.mean(fired[fam][k]):<14.1f}" for k in ORDER))
    pooled = {k: [v for f_ in PLAUSIBLE if f_ in fired for v in fired[f_][k]] for k in ORDER}
    ps = set().union(*[scen_seen[f_] for f_ in PLAUSIBLE if f_ in scen_seen]) or set()
    print("-" * W)
    print(f"{'PLAUSIBLE':<16}{len(pooled[ORDER[0]]):<8}{len(ps):<7}"
          + "".join(f"{100*np.mean(pooled[k]):<14.1f}" for k in ORDER))
    print(f"  (percentages; 1.0 would be chance at this threshold)\n")

    print("=" * W)
    print("PAIRED MEDIAN SHIFT (injected - clean) vs THE GAP NEEDED TO FIRE")
    print("=" * W)
    centre = {"one_sided": 0.0, "two_sided": 0.0, "full_mean": 1.0, "full_max": 1.0}
    print(f"{'family':<16}" + "".join(f"{k:<20}" for k in ORDER))
    print("-" * W)
    for fam in PLAUSIBLE:
        if fam not in delta:
            continue
        cells = []
        for k in ORDER:
            md = float(np.median(delta[fam][k]))
            gap = thr[k] - centre[k]
            cells.append(f"{md:+.3f} ({gap/md:.0f}x)" if md > 1e-9 else f"{md:+.3f} (inf)")
        print(f"{fam:<16}" + "".join(f"{c:<20}" for c in cells))
    print("-" * W)
    print("  (x) = how many times larger the shift would have to be to reach the")
    print("  threshold from the benign centre. Compare with the 5-scenario run.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"large_corpus_{CORPUS}.json", "w") as fh:
        json.dump({"thresholds": thr, "n_pairs": n_pairs,
                   "scenarios": {k: sorted(v) for k, v in scen_seen.items()},
                   "fired": {f_: {k: list(map(int, v)) for k, v in d.items()}
                             for f_, d in fired.items()},
                   "median_delta": {f_: {k: float(np.median(v)) for k, v in d.items()}
                                    for f_, d in delta.items()}}, fh, indent=2)
    print(f"[done] outputs/results/large_corpus_{CORPUS}.json")


if __name__ == "__main__":
    main()
