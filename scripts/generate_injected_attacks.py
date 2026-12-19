"""
Attack families that do not suppress motion  (Problem 7).

VERSION 3. Fixes three defects in v2:

  1. heading_bias re-integrated from frame `onset` instead of `onset+1`, so the
     modified path was one step (~1 m) ahead at the first frame: 100 m/s^2 of
     added acceleration. Every heading_bias run was rejected. It now also
     rotates the ACTUAL direction of motion rather than the recorded yaw, so a
     bias of zero reproduces the original trajectory exactly.
  2. acceleration used a multiplicative factor, whose added acceleration grows
     with speed, so fast vehicles were rejected for being fast. It now adds a
     bounded speed offset.
  3. attack_start_frame was written as a global frame number but `onset` indexes
     the agent's own track. For an agent absent at frame 0 these differ, and the
     oracle-onset evaluation would score the wrong frame.

The plausibility bound is on the INJECTION -- the second difference of the
displacement between modified and original -- not on the absolute acceleration
of the result. These are accident scenarios; the originals already brake and
turn harder than any limit we would impose on our own edit.

Per agent, the slowest ramp that satisfies the bound is used.

HONESTY NOTE FOR THE PAPER
    Trajectory-level injections, not simulator-enforced behaviours. Other
    agents do not react to them. Weaker evidence than a recorded attack.
"""

import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "data" / "attack_trajectories"
OUT_DIR = REPO_ROOT / "data" / "attack_trajectories_injected"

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


def ramp(k, n):
    if n <= 0:
        return 1.0
    t = min(max(k / n, 0.0), 1.0)
    return 3 * t ** 2 - 2 * t ** 3


def agent_track(run, tid):
    return [(i, fr["agents"][tid]) for i, fr in enumerate(run["trajectory"])
            if fr["agents"].get(tid) is not None]


def speeds_and_headings(track, dt):
    xs = [a["x"] for _, a in track]
    ys = [a["y"] for _, a in track]
    sp = [0.0]
    for i in range(1, len(xs)):
        sp.append(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / dt)
    hd = [math.radians(a["yaw_deg"]) for _, a in track]
    return xs, ys, sp, hd


def injection_peaks(xs, ys, yaw0, nx, ny, nyaw, dt):
    """Acceleration and yaw rate of the ADDED displacement only."""
    dx = [b - a for a, b in zip(xs, nx)]
    dy = [b - a for a, b in zip(ys, ny)]
    acc = 0.0
    for i in range(2, len(dx)):
        ax = (dx[i] - 2 * dx[i - 1] + dx[i - 2]) / (dt * dt)
        ay = (dy[i] - 2 * dy[i - 1] + dy[i - 2]) / (dt * dt)
        acc = max(acc, math.hypot(ax, ay))
    yr = 0.0
    for i in range(1, len(nyaw)):
        d0 = (yaw0[i] - yaw0[i - 1] + 180.0) % 360.0 - 180.0
        d1 = (nyaw[i] - nyaw[i - 1] + 180.0) % 360.0 - 180.0
        yr = max(yr, abs(d1 - d0) / dt)
    return acc, yr


def build(run, tid, onset, family, ramp_frames):
    """Return the modified arrays, or None if the agent is unusable."""
    dt = run["fixed_delta_seconds"]
    track = agent_track(run, tid)
    if len(track) < onset + MIN_TAIL:
        return None
    xs, ys, sp, hd = speeds_and_headings(track, dt)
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
            if step > 1e-9:
                ux, uy = dx0 / step, dy0 / step
            else:
                ux, uy = math.cos(hd[k]), math.sin(hd[k])
            cx += dx0 + ux * dv * r * dt
            cy += dy0 + uy * dv * r * dt
            nx[k], ny[k] = cx, cy

    elif family == "position_jump":
        psi = hd[onset]
        for k in range(onset, len(track)):
            nx[k] = xs[k] + math.cos(psi) * JUMP_M
            ny[k] = ys[k] + math.sin(psi) * JUMP_M
    else:
        raise ValueError(family)

    acc, yr = injection_peaks(xs, ys, yaw0, nx, ny, nyaw, dt)
    return track, nx, ny, nyaw, acc, yr


def build_plausible(run, tid, onset, family):
    """Slowest ramp that stays inside the bound. None if unusable or rejected."""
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
    if not SRC_DIR.is_dir():
        print(f"[error] {SRC_DIR} not found")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cleans = sorted(SRC_DIR.glob("*__clean.json"))
    print(f"[setup] {len(cleans)} clean recordings")

    written = 0
    skipped = defaultdict(int)
    rejected = defaultdict(int)
    report = []

    for cpath in cleans:
        scenario = cpath.name.split("__")[0]
        run = json.load(open(cpath))
        n_frames = len(run["trajectory"])
        shutil.copy(cpath, OUT_DIR / cpath.name)

        tids = set()
        for ap in SRC_DIR.glob(f"{scenario}__*__attacked.json"):
            ar = json.load(open(ap))
            bh = ((ar.get("attack_record") or {}).get("metadata") or {}).get(
                "enforced_behaviour") or {}
            tids |= {str(t) for t in bh.get("track_ids", []) if str(t) != "-1"}
        if not tids:
            print(f"[skip] {scenario}: no commanded agents")
            continue

        onsets = sorted({max(MIN_ONSET, int(n_frames * f)) for f in ONSET_FRACTIONS})
        onsets = [o for o in onsets if o + MIN_TAIL < n_frames]

        for family in FAMILIES:
            for onset in onsets:
                out = json.loads(json.dumps(run))
                peaks, global_onsets = [], []
                for tid in sorted(tids):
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
                    global_onsets.append(track[onset][0])
                    peaks.append((tid, acc, yr, rf))
                if not peaks:
                    continue

                start = min(global_onsets)
                out["attack_start_frame"] = start
                out["attack_duration_frames"] = None
                out["attack_active_until_end"] = True
                out["attack_record"] = {
                    "attack_type": family, "injected": True,
                    "metadata": {"enforced_behaviour": {
                        "track_ids": sorted(tids),
                        "description": f"trajectory-level {family} from frame {start}"}}}
                with open(OUT_DIR / f"{scenario}__inj-{family}-f{start}__attacked.json", "w") as f:
                    json.dump(out, f)
                written += 1
                for tid, acc, yr, rf in peaks:
                    report.append({"scenario": scenario, "family": family,
                                   "onset_track": onset, "onset_frame": start,
                                   "track_id": tid, "ramp_frames": rf,
                                   "added_accel": acc, "added_yaw_rate": yr})

    print(f"\n[done] wrote {written} runs")
    print("\n" + "=" * 78)
    print("PEAK ACCELERATION AND YAW RATE OF THE INJECTION ITSELF")
    print("=" * 78)
    print(f"{'family':<16}{'n':<5}{'added acc':<12}{'added yaw':<12}"
          f"{'ramps used':<14}{'rej':<6}{'skip':<6}")
    print("-" * 78)
    for fam in FAMILIES:
        rows = [r for r in report if r["family"] == fam]
        if not rows:
            print(f"{fam:<16}{0:<5}{'-':<12}{'-':<12}{'-':<14}"
                  f"{rejected[fam]:<6}{skipped[fam]:<6}")
            continue
        ramps = sorted({r["ramp_frames"] for r in rows})
        print(f"{fam:<16}{len(rows):<5}"
              f"{max(r['added_accel'] for r in rows):<12.2f}"
              f"{max(r['added_yaw_rate'] for r in rows):<12.2f}"
              f"{str(ramps):<14}{rejected[fam]:<6}{skipped[fam]:<6}")
    print("-" * 78)
    print(f"  limits: {MAX_ADDED_ACCEL} m/s^2, {MAX_ADDED_YAW_RATE} deg/s")
    print("  position_jump is exempt: a spoofed message need not be continuous.")
    print("  its 400 m/s^2 is 4 m in one 0.1 s frame -- by construction.")
    with open(OUT_DIR / "injection_report.json", "w") as f:
        json.dump({"written": written, "rejected": dict(rejected),
                   "skipped": dict(skipped), "rows": report}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
