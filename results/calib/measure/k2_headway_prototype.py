"""Exploration only (src/ untouched): the KHNC shield plus a time-headway check on the front vehicle.
THW = front gap / ego speed. FASTER is blocked when THW < H_FASTER; IDLE or FASTER becomes SLOWER when THW < H_EMERGENCY.
A lane change the shield already let through is not overridden. Rows: off and S0+headway, 2 baselines x 3 densities."""
import sys

import scripts.calibrate as cal
import src.envs.make_env as me
from src.config import load_config
from src.envs.record import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER
from src.envs.ttc import front_neighbor

H_FASTER, H_EMERGENCY, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
original = me.apply_shield


def headway_shield(road, ego, action, cfg):
    executed, reason = original(road, ego, action, cfg)
    if executed in (LANE_LEFT, LANE_RIGHT):
        return executed, reason
    thw = front_neighbor(road, ego).gap / max(ego.speed, 1e-6)
    if executed == FASTER and thw < H_FASTER:
        executed, reason = IDLE, "faster_blocked"
    if thw < H_EMERGENCY and executed != SLOWER:
        executed, reason = SLOWER, "emergency_brake"
    return executed, reason


me.apply_shield = headway_shield
df = cal.shield_table(load_config("configs"), ["S0"], 50)
df.insert(1, "h_faster", H_FASTER)
df.insert(2, "h_emergency", H_EMERGENCY)
df.to_csv(out, index=False)
print(df[["variant", "baseline", "density", "collision_rate", "mean_speed", "intervention_rate"]].round(3).to_string(index=False))
