"""
Why do injected sequences raise FEWER alarms than clean ones?

Aggregate rates cannot answer this. This script pairs every window: same
scenario, same agent, same frame, clean vs injected, and reports the signed
change in each statistic. It separates two hypotheses:

  H1 MASKING   The injection raises ||v||, and one_sided fires on shortfall
               (pred - actual), so a speed-up suppresses it. Predicts
               one_sided DOWN but full_mean/full_max UP.

  H2 EASIER    The injected path is more regular than the original accident
               trajectory, so PAMPOS predicts it better and ALL residuals
               fall. Predicts every statistic DOWN, and injected jerk BELOW
               clean jerk. This would be a confound in the generator and
               would invalidate the corpus.

Also splits by distance from the onset, to isolate windows whose seed
straddles the onset (seed clean, target injected) from windows fully inside
the injected region.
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
KIN = [0, 1, 2, 3, 4]
YAW_IDX = 4
N_FIT = 3000
PLAUSIBLE = ["lateral_drift", "heading_bias", "acceleration"]
ORDER = ["one_sided", "two_sided", "full_mean", "full_max"]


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


def jerk(arr, dt):
    """Mean magnitude of the third difference of position: trajectory roughness."""
    x, y = arr[:, 0], arr[:, 1]
    if len(x) < 4:
        return float("nan")
    jx = np.diff(x, n=3) / dt ** 3
    jy = np.diff(y, n=3) / dt ** 3
    return float(np.mean(np.hypot(jx, jy)))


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
        return dream_rollout(self.net, s.unsqueeze(0).to(self.dev), n).squeeze(0).cpu().numpy() \
            * self.sd + self.mn

    def residual(self, seed, actual):
        pred = self.predict(seed, actual.shape[0])
        r = np.abs(pred - actual)
        r[:, YAW_IDX] = np.abs(wrap(pred[:, YAW_IDX] - actual[:, YAW_IDX]))
        return r, np.linalg.norm(pred[:, 2:4], axis=1), np.linalg.norm(actual[:, 2:4], axis=1)


def stats_from(r, sp_p, sp_a, feat_mae):
    d = sp_p - sp_a
    nrm = r[:, KIN] / feat_mae[KIN]
    return {"one_sided": float(np.mean(np.maximum(d, 0.0))),
            "two_sided": float(np.mean(np.abs(d))),
            "full_mean": float(np.mean(nrm)),
            "full_max": float(np.max(nrm.mean(axis=0))),
            "_signed_speed": float(np.mean(d)),
            "_speed": float(np.mean(sp_a))}


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = np.load(REPO_ROOT / "data" / "processed" / "feature_stats.npz")
    m = M(REPO_ROOT / cfg["paths"]["checkpoint_dir"] / "pampos_baseline_best.pt",
          cfg, st["mean"], st["std"], dev)

    ds = DeepAccidentBenignDataset(data_root=REPO_ROOT / cfg["data"]["raw_dir"],
                                   seq_len=SEED_LEN + HORIZON)
    g = torch.Generator().manual_seed(cfg["training"]["seed"])
    vs = max(1, int(len(ds) * cfg["training"]["val_fraction"]))
    _, va = random_split(ds, [len(ds) - vs, vs], generator=g)
    acc = np.zeros(8)
    fit = list(va.indices)[:N_FIT]
    for i in fit:
        sq = ds.sequences[i]
        r, _, _ = m.residual(sq[:SEED_LEN], sq[SEED_LEN:SEED_LEN + HORIZON])
        acc += r.mean(axis=0)
    feat_mae = (acc / len(fit)).astype(np.float32)
    feat_mae[feat_mae < 1e-6] = 1e-6
    print(f"[setup] device {dev}; benign MAE x={feat_mae[0]:.3f} yaw={feat_mae[4]:.3f}\n")

    traj = REPO_ROOT / "data" / "attack_trajectories_injected"
    delta = defaultdict(lambda: defaultdict(list))      # family -> stat -> [inj - clean]
    lower = defaultdict(lambda: defaultdict(list))      # family -> stat -> [inj < clean]
    near = defaultdict(lambda: defaultdict(list))
    far = defaultdict(lambda: defaultdict(list))
    jerks = defaultdict(lambda: {"clean": [], "inj": []})

    for f in sorted(traj.glob("*__attacked.json")):
        scen, tag = f.name.split("__")[0], f.name.split("__")[1]
        family = tag.replace("inj-", "").rsplit("-f", 1)[0]
        if family not in PLAUSIBLE:
            continue
        ld = find_label_dir(REPO_ROOT / cfg["data"]["raw_dir"], scen)
        if ld is None:
            continue
        sens = sensors(ld)
        ra, rc = json.load(open(f)), json.load(open(traj / f"{scen}__clean.json"))
        dt = ra["fixed_delta_seconds"]
        for tid in commanded(ra):
            A, C = series(ra, tid, sens), series(rc, tid, sens)
            if A is None or C is None:
                continue
            nn = min(len(A), len(C))
            dep = np.abs(A[:nn, 0] - C[:nn, 0]) + np.abs(A[:nn, 1] - C[:nn, 1])
            nz = np.nonzero(dep > 1e-4)[0]
            if len(nz) == 0:
                continue
            k0 = int(nz[0])
            jerks[family]["clean"].append(jerk(C[k0:nn], dt))
            jerks[family]["inj"].append(jerk(A[k0:nn], dt))
            for k1 in range(max(k0, SEED_LEN), nn - HORIZON + 1):
                ri, pi, ai = m.residual(A[k1 - SEED_LEN:k1], A[k1:k1 + HORIZON])
                rc_, pc_, ac_ = m.residual(C[k1 - SEED_LEN:k1], C[k1:k1 + HORIZON])
                si = stats_from(ri, pi, ai, feat_mae)
                sc = stats_from(rc_, pc_, ac_, feat_mae)
                bucket = near if (k1 - k0) < 10 else far
                for k in ORDER + ["_signed_speed", "_speed"]:
                    d = si[k] - sc[k]
                    delta[family][k].append(d)
                    if k in ORDER:
                        lower[family][k].append(1 if d < 0 else 0)
                        bucket[family][k].append(d)

    W = 92
    print("=" * W)
    print("PAIRED CHANGE PER WINDOW:  injected - clean  (same scenario, agent, frame)")
    print("=" * W)
    print(f"{'family':<16}{'windows':<9}" + "".join(f"{k:<14}" for k in ORDER))
    print("-" * W)
    for fam in PLAUSIBLE:
        if fam not in delta:
            continue
        nw = len(delta[fam][ORDER[0]])
        print(f"{fam:<16}{nw:<9}"
              + "".join(f"{np.median(delta[fam][k]):<14.3f}" for k in ORDER))
    print("-" * W)
    print(f"{'% windows where injected is LOWER than clean':<25}")
    for fam in PLAUSIBLE:
        if fam not in lower:
            continue
        print(f"{fam:<16}{'':<9}"
              + "".join(f"{100*np.mean(lower[fam][k]):<14.1f}" for k in ORDER))
    print()

    print("=" * W)
    print("SPLIT BY DISTANCE FROM ONSET  (median injected - clean)")
    print("=" * W)
    for label, b in [("seed straddles onset (<10 frames)", near),
                     ("fully inside injection (>=10)", far)]:
        print(f"  {label}")
        print(f"  {'family':<14}" + "".join(f"{k:<14}" for k in ORDER))
        for fam in PLAUSIBLE:
            if fam in b and len(b[fam][ORDER[0]]):
                print(f"  {fam:<14}"
                      + "".join(f"{np.median(b[fam][k]):<14.3f}" for k in ORDER))
        print()

    print("=" * W)
    print("H1 MASKING vs H2 EASIER-TO-PREDICT")
    print("=" * W)
    print(f"{'family':<16}{'d signed (pred-act)':<22}{'d mean speed':<16}"
          f"{'jerk clean':<13}{'jerk inj':<13}")
    print("-" * W)
    for fam in PLAUSIBLE:
        if fam not in delta:
            continue
        jc = np.nanmean(jerks[fam]["clean"]); ji = np.nanmean(jerks[fam]["inj"])
        print(f"{fam:<16}{np.median(delta[fam]['_signed_speed']):<22.3f}"
              f"{np.median(delta[fam]['_speed']):<16.3f}{jc:<13.1f}{ji:<13.1f}")
    print("-" * W)
    print("  H1 predicts: d signed NEGATIVE, d mean speed POSITIVE, jerk unchanged.")
    print("  H2 predicts: jerk inj BELOW jerk clean, and full_mean/full_max NEGATIVE.")
    print("  Both can hold at once; the jerk columns are what settle H2.\n")

    out = REPO_ROOT / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "injection_paired.json", "w") as fh:
        json.dump({"median_delta": {f: {k: float(np.median(v)) for k, v in d.items()}
                                    for f, d in delta.items()},
                   "frac_lower": {f: {k: float(np.mean(v)) for k, v in d.items()}
                                  for f, d in lower.items()},
                   "jerk": {f: {"clean": float(np.nanmean(v["clean"])),
                                "inj": float(np.nanmean(v["inj"]))}
                            for f, v in jerks.items()}}, fh, indent=2)
    print("[done] outputs/results/injection_paired.json")


if __name__ == "__main__":
    main()
