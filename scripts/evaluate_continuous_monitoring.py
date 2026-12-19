"""
Continuous monitoring, baselines and scenario-disjoint evaluation
(Problem 6, answering SAC reviewer 1).

REVIEWER 1
    "The rollout evaluation starts immediately before a known attack onset,
     and all evaluated attacks suppress motion. It remains unclear whether
     the gain holds during continuous monitoring or normal braking and
     stopping. Simple motion-prediction baselines and scenario-disjoint
     evaluation would help establish this."

A  CONTINUOUS MONITORING -- slide the window, no knowledge of t0.
B  BENIGN BRAKING AS HARD NEGATIVES.
C  TRIVIAL BASELINES -- constant velocity, constant acceleration.
D  SCENARIO-DISJOINT THRESHOLD.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.model.pampos import PAMPOS
from src.model.dreaming import dream_rollout
from src.data_pipeline.deepaccident_loader import (
    parse_label_file, list_scenarios, get_frame_number, agent_feature_vector,
    EGO_TRACK_ID, UNTRACKED_TRACK_ID,
)

SEED_LEN = 10
HORIZON = 3
FA_PERCENTILE = 99.0
N_BENIGN_REF = 3000
BRAKE_DROP = 0.5
MIN_SEED_SPEED = 1.0


def predict_transformer(mw, seed, horizon):
    s = ((torch.from_numpy(seed).float() - mw.m) / mw.s).unsqueeze(0).to(mw.dev)
    im = dream_rollout(mw.net, s, horizon).squeeze(0).cpu().numpy()
    return im * mw.sd + mw.mn


def predict_constant_velocity(_, seed, horizon):
    return np.repeat(seed[-1:].copy(), horizon, axis=0)


def predict_constant_acceleration(_, seed, horizon):
    last, prev = seed[-1], seed[-2]
    dv = last[2:4] - prev[2:4]
    out = np.repeat(last[None, :].copy(), horizon, axis=0)
    for k in range(horizon):
        out[k, 2:4] = last[2:4] + (k + 1) * dv
    return out


PREDICTORS = {
    "transformer rollout": predict_transformer,
    "constant velocity": predict_constant_velocity,
    "constant acceleration": predict_constant_acceleration,
}


def shortfall(predict, mw, seed, actual):
    im = predict(mw, seed, actual.shape[0])
    return float(np.mean(np.maximum(
        np.linalg.norm(im[:, 2:4], axis=1) - np.linalg.norm(actual[:, 2:4], axis=1), 0.0)))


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


def benign_windows_by_scenario(data_root, seq_len):
    out = {}
    for scenario_type_dir in sorted(Path(data_root).glob("*_normal")):
        for scenario_name in list_scenarios(scenario_type_dir):
            label_dir = scenario_type_dir / "ego_vehicle" / "label" / scenario_name
            frame_files = sorted(label_dir.glob("*.txt"), key=lambda p: get_frame_number(p.name))
            frames = []
            for ff in frame_files:
                parsed = parse_label_file(ff)
                ego = next((o for o in parsed["objects"] if o["track_id"] == EGO_TRACK_ID), None)
                frames.append({"objects": parsed["objects"], "ego_obj": ego})
            track_entries = {}
            for fi, fr in enumerate(frames):
                if fr["ego_obj"] is None:
                    continue
                for obj in fr["objects"]:
                    if obj["track_id"] in (EGO_TRACK_ID, UNTRACKED_TRACK_ID):
                        continue
                    track_entries.setdefault(obj["track_id"], []).append((fi, obj))
            ws = []
            for _, entries in track_entries.items():
                if len(entries) < seq_len:
                    continue
                for st in range(0, len(entries) - seq_len + 1, seq_len):
                    chunk = entries[st:st + seq_len]
                    ws.append(np.array(
                        [agent_feature_vector(o, frames[fi]["ego_obj"]) for fi, o in chunk],
                        dtype=np.float32))
            if ws:
                out.setdefault(scenario_name, []).extend(ws)
    return out


def is_braking(window):
    sp = np.linalg.norm(window[:, 2:4], axis=1)
    if sp[SEED_LEN - 1] < MIN_SEED_SPEED:
        return False
    return sp[-1] <= BRAKE_DROP * sp[SEED_LEN - 1]


def main():
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = np.load(REPO_ROOT / "data" / "processed" / "feature_stats.npz")
    mw = M(REPO_ROOT / cfg["paths"]["checkpoint_dir"] / "pampos_baseline_best.pt",
           cfg, st["mean"], st["std"], dev)
    data_root = REPO_ROOT / cfg["data"]["raw_dir"]

    print("[setup] building benign windows WITH scenario names...")
    by_scen = benign_windows_by_scenario(data_root, SEED_LEN + HORIZON)
    n_tot = sum(len(v) for v in by_scen.values())
    print(f"[setup] {len(by_scen)} scenarios, {n_tot} windows")

    traj = REPO_ROOT / "data" / "attack_trajectories"
    attacked_scen = sorted({f.name.split("__")[0] for f in traj.glob("*__attacked.json")})
    print(f"[setup] {len(attacked_scen)} attacked scenarios")

    disjoint = [s for s in by_scen if s not in set(attacked_scen)]
    overlap = [s for s in by_scen if s in set(attacked_scen)]
    print(f"[setup] benign scenarios NOT attacked: {len(disjoint)}; overlapping: {len(overlap)}")

    rng = np.random.default_rng(0)

    def sample(pool_scen, n):
        ws = [w for s in pool_scen for w in by_scen[s]]
        if not ws:
            return []
        idx = rng.choice(len(ws), size=min(n, len(ws)), replace=False)
        return [ws[i] for i in idx]

    ref_all = sample(list(by_scen.keys()), N_BENIGN_REF)
    ref_disjoint = sample(disjoint, N_BENIGN_REF)

    print("\n" + "=" * 94)
    print("PART B + C -- BASELINES, AND WHAT THE STATISTIC DOES ON LEGITIMATE BRAKING")
    print("=" * 94)
    print(f"  threshold = {FA_PERCENTILE:g}th percentile of benign shortfall "
          f"({len(ref_all)} windows)\n")
    print(f"{'predictor':<26}{'threshold':<13}{'FA all %':<12}"
          f"{'FA braking %':<15}{'n braking':<12}{'disjoint thr':<14}")
    print("-" * 94)

    thresholds, part_bc = {}, []
    brake_pool = [w for w in ref_all if is_braking(w)]
    for name, predict in PREDICTORS.items():
        sf_all = np.array([shortfall(predict, mw, w[:SEED_LEN], w[SEED_LEN:]) for w in ref_all])
        thr = float(np.percentile(sf_all, FA_PERCENTILE))
        sf_brake = np.array([shortfall(predict, mw, w[:SEED_LEN], w[SEED_LEN:])
                             for w in brake_pool]) if brake_pool else np.array([])
        fa_all = 100.0 * float((sf_all > thr).mean())
        fa_brake = 100.0 * float((sf_brake > thr).mean()) if sf_brake.size else float("nan")
        thr_dis = float("nan")
        if ref_disjoint:
            sf_dis = np.array([shortfall(predict, mw, w[:SEED_LEN], w[SEED_LEN:])
                               for w in ref_disjoint])
            thr_dis = float(np.percentile(sf_dis, FA_PERCENTILE))
        thresholds[name] = (thr, thr_dis)
        print(f"{name:<26}{thr:<13.4f}{fa_all:<12.2f}{fa_brake:<15.2f}"
              f"{len(brake_pool):<12}{thr_dis:<14.4f}")
        part_bc.append({"predictor": name, "threshold": thr, "fa_all": fa_all,
                        "fa_braking": fa_brake, "n_braking": len(brake_pool),
                        "threshold_disjoint": thr_dis})
    print("-" * 94)
    print("  If FA braking is far above FA all, the statistic cannot tell an attack")
    print("  from a red light.")

    print("\n" + "=" * 94)
    print("PART A -- ORACLE ONSET VERSUS CONTINUOUS MONITORING")
    print("=" * 94)

    results = {name: {"oracle_hit": 0, "oracle_tot": 0, "cont_hit": 0, "cont_tot": 0,
                      "latency": [], "seq_fa_hit": 0, "seq_fa_tot": 0,
                      "win_fa_hit": 0, "win_fa_tot": 0} for name in PREDICTORS}

    for s in attacked_scen:
        ld = find_label_dir(data_root, s)
        if ld is None:
            continue
        sens = sensors(ld)
        clean_path = traj / f"{s}__clean.json"
        if not clean_path.exists():
            continue
        rc = json.load(open(clean_path))
        for f in sorted(traj.glob(f"{s}__*__attacked.json")):
            ra = json.load(open(f))
            t0 = ra["attack_start_frame"]
            for tid in commanded(ra):
                A = series(ra, tid, sens)
                C = series(rc, tid, sens)
                if A is None or C is None:
                    continue
                if t0 < SEED_LEN or t0 + HORIZON > min(len(A), len(C)):
                    continue
                for name, predict in PREDICTORS.items():
                    thr = thresholds[name][0]
                    sa = shortfall(predict, mw, A[t0 - SEED_LEN:t0], A[t0:t0 + HORIZON])
                    results[name]["oracle_tot"] += 1
                    results[name]["oracle_hit"] += int(sa > thr)

                    first = None
                    for t in range(SEED_LEN, len(A) - HORIZON + 1):
                        if shortfall(predict, mw, A[t - SEED_LEN:t], A[t:t + HORIZON]) > thr:
                            first = t
                            break
                    results[name]["cont_tot"] += 1
                    if first is not None:
                        results[name]["cont_hit"] += 1
                        results[name]["latency"].append(first - t0)

                    flagged_any = False
                    for t in range(SEED_LEN, len(C) - HORIZON + 1):
                        results[name]["win_fa_tot"] += 1
                        if shortfall(predict, mw, C[t - SEED_LEN:t], C[t:t + HORIZON]) > thr:
                            results[name]["win_fa_hit"] += 1
                            flagged_any = True
                    results[name]["seq_fa_tot"] += 1
                    results[name]["seq_fa_hit"] += int(flagged_any)

    print(f"{'predictor':<26}{'oracle onset':<18}{'continuous':<18}"
          f"{'latency':<14}{'window FA %':<14}{'SEQUENCE FA %':<14}")
    print("-" * 94)
    part_a = []
    for name in PREDICTORS:
        r = results[name]
        orc = 100.0 * r["oracle_hit"] / r["oracle_tot"] if r["oracle_tot"] else float("nan")
        con = 100.0 * r["cont_hit"] / r["cont_tot"] if r["cont_tot"] else float("nan")
        lat = float(np.median(r["latency"])) if r["latency"] else float("nan")
        wfa = 100.0 * r["win_fa_hit"] / r["win_fa_tot"] if r["win_fa_tot"] else float("nan")
        sfa = 100.0 * r["seq_fa_hit"] / r["seq_fa_tot"] if r["seq_fa_tot"] else float("nan")
        print(f"{name:<26}{orc:>5.1f} ({r['oracle_hit']}/{r['oracle_tot']})     "
              f"{con:>5.1f} ({r['cont_hit']}/{r['cont_tot']})     "
              f"{lat:>6.1f} fr     {wfa:>8.2f}      {sfa:>8.2f}")
        part_a.append({"predictor": name, "oracle_rate": orc, "continuous_rate": con,
                       "median_latency_frames": lat, "per_window_fa": wfa,
                       "per_sequence_fa": sfa, "oracle_hit": r["oracle_hit"],
                       "oracle_tot": r["oracle_tot"], "cont_hit": r["cont_hit"],
                       "cont_tot": r["cont_tot"]})
    print("-" * 94)
    print("  Negative latency = the first alarm fires BEFORE the attack starts.")
    print("  SEQUENCE FA = share of clean sequences flagged at least once. That is")
    print("  what an operator experiences; per-window FA is not.")

    out_dir = REPO_ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "continuous_monitoring.json", "w") as f:
        json.dump({"seed_len": SEED_LEN, "horizon": HORIZON,
                   "fa_percentile": FA_PERCENTILE, "n_benign_ref": len(ref_all),
                   "n_scenarios_total": len(by_scen),
                   "n_scenarios_attacked": len(attacked_scen),
                   "n_scenarios_disjoint": len(disjoint),
                   "brake_drop": BRAKE_DROP,
                   "baselines_and_braking": part_bc,
                   "oracle_vs_continuous": part_a}, f, indent=2)
    print("\n[done] saved to outputs/results/continuous_monitoring.json")


if __name__ == "__main__":
    main()
