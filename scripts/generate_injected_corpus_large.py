"""
PROBLEM 8 — grow the attack corpus beyond 5 scenarios.

R2: "The environment-attack test is small (83 sequences)". On inspection the
83 sequences are 6 recorded scenarios (105 agent-attack pairs), of which 5
carry commanded agents. CARLA is not installed, so the RECORDED corpus
cannot grow.

The INJECTED corpus can. generate_injected_attacks.py v3 read its clean
trajectories from data/attack_trajectories/*__clean.json, which exist only
for those 6 scenarios. But the injection needs nothing from those files that
the DeepAccident label files do not already provide: parse_label_file gives
x, y, yaw, vx, vy, track_id, point_count and is_camera_visible for EVERY
scenario. So this script builds the clean run directly from the labels and
injects into any number of scenarios.

The injection geometry and the plausibility bound are IDENTICAL to v3: the
second difference of the displacement between modified and original, capped
at 2.5 m/s^2 and 25 deg/s, with the slowest ramp per agent that satisfies it.
Nothing about the method changes; only the number of scenarios it runs on.

HONESTY NOTE FOR THE PAPER
    This grows the TRAJECTORY-LEVEL corpus. It does not grow the
    simulator-enforced one, which stays at 6 scenarios. Other agents still
    do not react to the injection. Report the two corpora separately and
    never pool them.

Env:
    MAX_SCENARIOS   cap on scenarios (default 120; 0 = no cap)
    MAX_AGENTS      commanded agents per scenario (default 3)
"""

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data_pipeline.deepaccident_loader import (
    parse_label_file, list_scenarios, get_frame_number, EGO_TRACK_ID,
    UNTRACKED_TRACK_ID,
)

import yaml

OUT_DIR = REPO_ROOT / "data" / "attack_trajectories_injected_large"
DT = 0.1
ONSET_FRACTIONS = [0.25, 0.45, 0.65]
MIN_ONSET = 25
MIN_TAIL = 20
RAMP_CANDIDATES = [30, 45, 60, 80]

LATERAL_DRIFT_M = 1.8
HEADING_BIAS_DEG = 8.0
ACCEL_FRACTION = 0.45
MAX_ADDED_SPEED = 4.0
JUMP_M = 4.0

MAX_ADDED_ACCEL = 2.5
MAX_ADDED_YAW_RATE = 25.0

FAMILIES = ["lateral_drift", "heading_bias", "acceleration", "position_jump"]
MIN_TRACK_FRAMES = 60
MIN_MEAN_SPEED = 2.0


def ramp(k, n):
    if n <= 0:
        return 1.0
    t = min(max(k / n, 0.0), 1.0)
    return 3 * t ** 2 - 2 * t ** 3


def build_run(scenario_dir, scenario):
    """A clean run in the attack_trajectories schema, straight from labels."""
    label_dir = Path(scenario_dir) / "ego_vehicle" / "label" / scenario
    files = sorted(label_dir.glob("*.txt"), key=lambda p: get_frame_number(p.name))
    if not files:
        return None
    traj = []
    for f in files:
        parsed = parse_label_file(f)
        agents = {}
        for o in parsed["objects"]:
            if o["track_id"] in (EGO_TRACK_ID, UNTRACKED_TRACK_ID):
                continue
            agents[str(o["track_id"])] = {
                "x": o["x"], "y": o["y"], "yaw_deg": math.degrees(o["yaw"]),
            }
        traj.append({"agents": agents})
    return {"fixed_delta_seconds": DT, "trajectory": traj}


def pick_agents(run, max_agents):
    """Moving agents present long enough to carry an injection."""
    seen = defaultdict(list)
    for i, fr in enumerate(run["trajectory"]):
        for tid, a in fr["agents"].items():
            seen[tid].append((i, a))
    out = []
    for tid, entries in seen.items():
        if len(entries) < MIN_TRACK_FRAMES:
            continue
        xs = [a["x"] for _, a in entries]
        ys = [a["y"] for _, a in entries]
        sp = [math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / DT
              for i in range(1, len(xs))]
        if sp and (sum(sp) / len(sp)) >= MIN_MEAN_SPEED:
            out.append((tid, len(entries), sum(sp) / len(sp)))
    out.sort(key=lambda r: -r[1])
    return [tid for tid, _, _ in out[:max_agents]]


def agent_track(run, tid):
    return [(i, fr["agents"][tid]) for i, fr in enumerate(run["trajectory"])
            if fr["agents"].get(tid) is not None]


def speeds_and_headings(track):
    xs = [a["x"] for _, a in track]
    ys = [a["y"] for _, a in track]
    sp = [0.0]
    for i in range(1, len(xs)):
        sp.append(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / DT)
    hd = [math.radians(a["yaw_deg"]) for _, a in track]
    return xs, ys, sp, hd


def injection_peaks(xs, ys, yaw0, nx, ny, nyaw):
    dx = [b - a for a, b in zip(xs, nx)]
    dy = [b - a for a, b in zip(ys, ny)]
    acc = 0.0
    for i in range(2, len(dx)):
        ax = (dx[i] - 2 * dx[i - 1] + dx[i - 2]) / (DT * DT)
        ay = (dy[i] - 2 * dy[i - 1] + dy[i - 2]) / (DT * DT)
        acc = max(acc, math.hypot(ax, ay))
    yr = 0.0
    for i in range(1, len(nyaw)):
        d0 = (yaw0[i] - yaw0[i - 1] + 180.0) % 360.0 - 180.0
        d1 = (nyaw[i] - nyaw[i - 1] + 180.0) % 360.0 - 180.0
        yr = max(yr, abs(d1 - d0) / DT)
    return acc, yr


def build(run, tid, onset, family, ramp_frames):
    track = agent_track(run, tid)
    if len(track) < onset + MIN_TAIL:
        return None
    xs, ys, sp, hd = speeds_and_headings(track)
    if sum(1 for s in sp[onset:] if s > 1.0) < MIN_TAIL // 2:
        return None
    nx, ny = list(xs), list(ys)
    yaw0 = [a["yaw_deg"] for _, a in track]
    nyaw = list(yaw0)

    if family == "lateral_drift":
        for k in range(onset, len(track)):
            r = ramp(k - onset, ramp_frames)
            psi = hd[k]
            nx[k] = xs[k] - math.sin(psi) * LATERAL_DRIFT_M * r
            ny[k] = ys[k] + math.cos(psi) * LATERAL_DRIFT_M * r

    elif family == "heading_bias":
        cx, cy = xs[onset], ys[onset]
        for k in range(onset + 1, len(track)):
            r = ramp(k - onset, ramp_frames)
            dx0, dy0 = xs[k] - xs[k - 1], ys[k] - ys[k - 1]
            step = math.hypot(dx0, dy0)
            base = math.atan2(dy0, dx0) if step > 1e-9 else hd[k]
            psi = base + math.radians(HEADING_BIAS_DEG) * r
            cx += math.cos(psi) * step
            cy += math.sin(psi) * step
            nx[k], ny[k] = cx, cy
            nyaw[k] = yaw0[k] + HEADING_BIAS_DEG * r

    elif family == "acceleration":
        v0 = max(sp[onset], 1.0)
        dv = min(ACCEL_FRACTION * v0, MAX_ADDED_SPEED)
        cx, cy = xs[onset], ys[onset]
        for k in range(onset + 1, len(track)):
            r = ramp(k - onset, ramp_frames)
            dx0, dy0 = xs[k] - xs[k - 1], ys[k] - ys[k - 1]
            step = math.hypot(dx0, dy0)
            ux, uy = (dx0 / step, dy0 / step) if step > 1e-9 else (math.cos(hd[k]),
                                                                   math.sin(hd[k]))
            cx += dx0 + ux * dv * r * DT
            cy += dy0 + uy * dv * r * DT
            nx[k], ny[k] = cx, cy

    elif family == "position_jump":
        psi = hd[onset]
        for k in range(onset, len(track)):
            nx[k] = xs[k] + math.cos(psi) * JUMP_M
            ny[k] = ys[k] + math.sin(psi) * JUMP_M
    else:
        raise ValueError(family)

    acc, yr = injection_peaks(xs, ys, yaw0, nx, ny, nyaw)
    return track, nx, ny, nyaw, acc, yr


def build_plausible(run, tid, onset, family):
    last = None
    for rf in RAMP_CANDIDATES:
        res = build(run, tid, onset, family, rf)
        if res is None:
            return None, "skip", None
        last = res
        if family == "position_jump":
            return res, "ok", rf
        if res[4] <= MAX_ADDED_ACCEL and res[5] <= MAX_ADDED_YAW_RATE:
            return res, "ok", rf
    return last, "reject", None


def main():
    max_scen = int(os.environ.get("MAX_SCENARIOS", "120"))
    max_agents = int(os.environ.get("MAX_AGENTS", "3"))
    with open(REPO_ROOT / "configs" / "pampos_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    data_root = REPO_ROOT / cfg["data"]["raw_dir"]

    pairs = []
    for d in sorted(data_root.glob("*_normal")):
        for s in list_scenarios(d):
            pairs.append((d, s))
    print(f"[setup] {len(pairs)} benign scenarios available in DeepAccident")
    if max_scen > 0:
        pairs = pairs[:max_scen]
    print(f"[setup] using {len(pairs)}, up to {max_agents} agents each")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected = defaultdict(int)
    skipped = defaultdict(int)
    report = []
    used_scen = 0

    for si, (sdir, scen) in enumerate(pairs):
        run = build_run(sdir, scen)
        if run is None or len(run["trajectory"]) < MIN_ONSET + MIN_TAIL + 10:
            continue
        tids = pick_agents(run, max_agents)
        if not tids:
            continue
        used_scen += 1
        n_frames = len(run["trajectory"])
        with open(OUT_DIR / f"{scen}__clean.json", "w") as f:
            json.dump(run, f)

        onsets = sorted({max(MIN_ONSET, int(n_frames * fr)) for fr in ONSET_FRACTIONS})
        onsets = [o for o in onsets if o + MIN_TAIL < n_frames]

        for family in FAMILIES:
            for onset in onsets:
                out = json.loads(json.dumps(run))
                peaks, globals_ = [], []
                for tid in tids:
                    res, status, rf = build_plausible(run, tid, onset, family)
                    if status == "skip":
                        skipped[family] += 1
                        continue
                    if status == "reject":
                        rejected[family] += 1
                        continue
                    track, nx, ny, nyaw, acc, yr = res
                    for j, (fi, _) in enumerate(track):
                        a = out["trajectory"][fi]["agents"][tid]
                        a["x"], a["y"], a["yaw_deg"] = nx[j], ny[j], nyaw[j]
                    globals_.append(track[onset][0])
                    peaks.append((tid, acc, yr, rf))
                if not peaks:
                    continue
                start = min(globals_)
                out["attack_record"] = {
                    "attack_type": family, "injected": True,
                    "metadata": {"enforced_behaviour": {
                        "track_ids": tids,
                        "description": f"trajectory-level {family} from frame {start}"}}}
                out["attack_start_frame"] = start
                with open(OUT_DIR / f"{scen}__inj-{family}-f{start}__attacked.json", "w") as f:
                    json.dump(out, f)
                written += 1
                for tid, acc, yr, rf in peaks:
                    report.append({"scenario": scen, "family": family,
                                   "onset_frame": start, "track_id": tid,
                                   "ramp_frames": rf, "added_accel": acc,
                                   "added_yaw_rate": yr})
        if (si + 1) % 20 == 0:
            print(f"  ...{si + 1}/{len(pairs)} scenarios, {written} runs so far",
                  flush=True)

    print(f"\n[done] {used_scen} scenarios usable, {written} attacked runs written")
    print("\n" + "=" * 80)
    print("INJECTION, ACROSS THE LARGE CORPUS")
    print("=" * 80)
    print(f"{'family':<16}{'n':<7}{'scenarios':<12}{'added acc':<12}{'added yaw':<12}"
          f"{'rej':<7}{'skip':<7}")
    print("-" * 80)
    for fam in FAMILIES:
        rows = [r for r in report if r["family"] == fam]
        ns = len({r["scenario"] for r in rows})
        if rows:
            print(f"{fam:<16}{len(rows):<7}{ns:<12}"
                  f"{max(r['added_accel'] for r in rows):<12.2f}"
                  f"{max(r['added_yaw_rate'] for r in rows):<12.2f}"
                  f"{rejected[fam]:<7}{skipped[fam]:<7}")
        else:
            print(f"{fam:<16}{0:<7}{0:<12}{'-':<12}{'-':<12}"
                  f"{rejected[fam]:<7}{skipped[fam]:<7}")
    print("-" * 80)
    print(f"  limits {MAX_ADDED_ACCEL} m/s^2, {MAX_ADDED_YAW_RATE} deg/s; "
          f"position_jump exempt by construction")
    print(f"\n  COMPARE: the recorded corpus is 6 scenarios and cannot grow "
          f"without CARLA.\n  Report the two separately; never pool them.")
    with open(OUT_DIR / "injection_report.json", "w") as f:
        json.dump({"scenarios_used": used_scen, "written": written,
                   "rejected": dict(rejected), "skipped": dict(skipped),
                   "rows": report}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
