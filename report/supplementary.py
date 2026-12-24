"""Supplementary numbers (table S) for report/report.md.

Every number the report uses that is in no table of figures/full is recomputed here from results/full and configs/,
with the frozen library code (src/ is only read, never changed). Run from the repository root:

    .venv/Scripts/python report/supplementary.py

Writes report/supplementary.csv and report/supplementary.md. These numbers are not part of the pre-registered
decision rules; they describe the data.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.eval.aggregate import load_eval, main_runs, per_run  # noqa: E402
from src.eval.hypotheses import _e2_rewards  # noqa: E402
from src.envs.rewards import _combine  # noqa: E402
from src.eval.stats import _spearman, summarize, wilson_interval  # noqa: E402

OUT = Path(__file__).with_name("supplementary")
MAIN4 = ["default", "A", "B", "C"]
DENS = ["low", "medium", "high"]

cfg = load_config(ROOT / "configs")
ev = {s: load_eval(ROOT / "results", "full", s) for s in ("final", "select")}
runs = per_run(ev["final"], cfg)
rows = []


def add(sid: str, what: str, value: str, source: str) -> None:
    rows.append({"id": sid, "what": what, "value": value, "source": source})


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def base(name: str, seed_set: str = "final") -> pd.DataFrame:
    e = ev[seed_set]
    return e[e.subject == f"baseline__{name}"]


def runs_of(algo: str, rewards, density: str, shield: bool, frame: pd.DataFrame = runs) -> pd.DataFrame:
    m = main_runs(frame)
    return m[(m.algo == algo) & m.reward.isin(rewards) & (m.test_density == density) & (m.shield_test == shield)]


def episodes(algo: str, rewards, density: str, shield: bool, seed_set: str) -> pd.DataFrame:
    e = ev[seed_set]
    keep = ((e.kind == "run") & (e.density == "medium") & (e.shield_train == "none") & (e.variant == "default")
            & (e.obs == "kinematics") & (e.algo == algo) & e.reward.isin(rewards)
            & (e.test_density == density) & (e.shield_test == shield))
    return e[keep]


SRC_EVAL = "results/full/eval/{set}/baseline__{name}.csv"

# S1: random policy, collision rate per density, with and without shield (final set)
r = base("random")
vals = [f"{d} {'shield' if s else 'none'} {pct(r[(r.test_density == d) & (r.shield_test == s)].crashed.mean())}"
        for s in (False, True) for d in DENS]
add("S1", "random: collision rate per density, without / with shield (final, 50 episodes per cell)",
    "; ".join(vals), SRC_EVAL.format(set="final", name="random"))

# S2, S3: random + shield and slower at high density, final and select, pooled with a Wilson interval
for sid, name, shield in (("S2", "random", True), ("S3", "slower", False)):
    parts = []
    k_all = n_all = 0
    for s in ("final", "select"):
        b = base(name, s)
        b = b[(b.test_density == "high") & (b.shield_test == shield)]
        k, n = int(b.crashed.sum()), len(b)
        k_all, n_all = k_all + k, n_all + n
        parts.append(f"{s} {k}/{n} ({pct(k / n)})")
    lo, hi = wilson_interval(k_all, n_all)
    parts.append(f"pooled {k_all}/{n_all} ({pct(k_all / n_all)}; Wilson 95% {pct(lo)}-{pct(hi)})")
    add(sid, f"{name}{' + shield' if shield else ''}: collisions at high density", "; ".join(parts),
        "results/full/eval/{final,select}/baseline__" + name + ".csv")

# S4: on the final set, does random + shield survive the episodes where slower crashes (high density)?
sl, ra = base("slower"), base("random")
crash_seeds = set(sl[(sl.test_density == "high") & ~sl.shield_test & sl.crashed].eval_seed)
rs = ra[(ra.test_density == "high") & ra.shield_test & ra.eval_seed.isin(crash_seeds)]
add("S4", "final, high: episodes where slower crashes, and how many of them random + shield also crashes",
    f"slower crashes {len(crash_seeds)}; random + shield crashes {int(rs.crashed.sum())} of them",
    "results/full/eval/final/baseline__{slower,random}.csv")

# S5: Double DQN default, shield intervention rate at medium density (mean of 5 runs, final)
x = runs_of("ddqn", ["default"], "medium", True)
add("S5", "Double DQN default, medium, with shield: share of steps where the shield replaced the action",
    f"mean of {len(x)} runs {x.intervention_rate.mean():.1f}% (IQM in table E4b)",
    "results/full/eval/final/ddqn__default__medium__none__default__kinematics__s*.csv")

# S6: Double DQN default + shield, high density, final + select: crash partners and last executed action
e = pd.concat([episodes("ddqn", ["default"], "high", True, s) for s in ("final", "select")])
c = e[e.crashed.astype(bool)]
front = c[c.crash_partner == "front"]
slower_last = int(front.last_actions.str.split(">").str[-1].eq("SLOWER").sum())
add("S6", "Double DQN default + shield, high density, final + select (5 runs x 50 episodes x 2 sets)",
    f"{len(c)} crashes in {len(e)} episodes; {len(front)} into the front car; "
    f"last executed action SLOWER in {slower_last} of those", "results/full/eval/{final,select}/ddqn__default__*")

# S7: Double DQN reward B, per seed (medium, no shield)
x = runs_of("ddqn", ["B"], "medium", False).sort_values("seed")
add("S7", "Double DQN B, medium, no shield: mean speed and collision rate per seed",
    "; ".join(f"s{int(t.seed)} {t.mean_speed:.1f} m/s, {pct(t.collision_rate)}" for t in x.itertuples()),
    "results/full/eval/final/ddqn__B__medium__none__default__kinematics__s*.csv")

# S8: E2 collision rate per collision weight, mean of 5 runs (medium, no shield)
e2 = _e2_rewards(cfg)
for algo in ("ddqn", "ppo"):
    x = runs_of(algo, e2, "medium", False)
    g = x.groupby("reward").collision_rate.mean()
    order = sorted(e2, key=lambda w: abs(cfg.rewards[w].weights.get("collision", 0.0)))
    add("S8" + algo[0], f"E2, {algo}: collision rate per reward, mean of 5 runs (medium, no shield)",
        "; ".join(f"{w} (w={abs(cfg.rewards[w].weights['collision']):g}) {pct(g[w])}" for w in order),
        "results/full/eval/final/" + algo + "__C*__medium__none__default__kinematics__s*.csv")

# S9: Double DQN Spearman correlation of collision weight with collision rate at each density
vals = []
for d in DENS:
    x = runs_of("ddqn", e2, d, False)
    w = x.reward.map(lambda r: abs(cfg.rewards[r].weights.get("collision", 0.0))).to_numpy(dtype=float)
    vals.append(f"{d} {_spearman(w, x.collision_rate.to_numpy(dtype=float)):+.2f}")
add("S9", "E2, Double DQN: Spearman correlation of collision weight with collision rate, per test density "
    "(no shield; medium is the H1a statistic)", "; ".join(vals), "as S8")

# S10: lane reversals (Double DQN, medium, no shield) and the K4 flags of plan 2 Task 6
x = runs_of("ddqn", MAIN4, "medium", False)
g = x.groupby("reward").lane_reversals.mean()
add("S10", "Double DQN, medium, no shield: lane reversals per episode, mean of 5 runs",
    "; ".join(f"{w} {g[w]:.1f}" for w in MAIN4), "results/full/eval/final/ddqn__{default,A,B,C}__*")
flags = []
x = main_runs(runs)
x = x[x.reward.isin(MAIN4 + e2) & ~x.shield_test]
for t in x.sort_values(["algo", "reward", "seed", "test_density"]).itertuples():
    f = []
    if t.act_share_SLOWER >= 0.9:
        f.append("slow")
    if t.collision_rate >= 0.8 and t.steps <= 10:
        f.append("early_crash")
    if t.lane_reversals >= 5:
        f.append(f"zigzag {t.lane_reversals:.1f}")
    if f:
        flags.append(f"{t.algo} {t.reward} s{int(t.seed)} {t.test_density}: {', '.join(f)}")
add("S11", "K4 flags (slow, early_crash, zigzag) on E1 and E2 runs, every test density, no shield",
    "; ".join(flags) if flags else "none", "results/full/eval/final/*__medium__none__default__kinematics__s*.csv")

# S12: PPO at low density compared with medium (main rewards, no shield, means of 5 runs per reward)
x = main_runs(runs)
x = x[(x.algo == "ppo") & x.reward.isin(MAIN4) & ~x.shield_test]
desc = []
for d in ("low", "medium"):
    g = x[x.test_density == d].groupby("reward")
    fa, sp = g.act_share_FASTER.mean(), g.mean_speed.mean()
    desc.append(f"{d}: FASTER {pct(fa.min())}-{pct(fa.max())}, speed {sp.min():.1f}-{sp.max():.1f} m/s")
f = pd.read_csv(ROOT / "results/full/failures.csv", keep_default_na=False)
f["used"] = f.category.where(f.category.str.strip() != "", f.suggested)
low = f[(f.kind == "run") & (f.algo == "ppo") & f.reward.isin(MAIN4) & (f.test_density == "low")
        & (f.shield_test.astype(str) == "False") & f.subject.str.contains("__medium__none__default__kinematics__s")]
desc.append(f"crashes at low density: {len(low)}, rear_end_by_ego {pct((low.used == 'rear_end_by_ego').mean())}")
add("S12", "PPO, main rewards, no shield: action share and speed at low vs medium density (range over the four "
    "rewards of the mean of 5 runs); crash types at low density", "; ".join(desc),
    "results/full/eval/final/ppo__{default,A,B,C}__*; results/full/failures.csv")

# S13, S14: crash types of Double DQN (main rewards), from failures.csv (category if filled, else suggested)
dd = f[(f.kind == "run") & (f.algo == "ddqn") & f.reward.isin(MAIN4)
       & f.subject.str.contains("__medium__none__default__kinematics__s")]
parts = []
for s in ("False", "True"):
    h = dd[(dd.test_density == "high") & (dd.shield_test.astype(str) == s)]
    parts.append(f"{'shield' if s == 'True' else 'none'}: lane_change_conflict {(h.used == 'lane_change_conflict').sum()}, "
                 f"rear_end_by_ego {(h.used == 'rear_end_by_ego').sum()}")
add("S13", "Double DQN, main rewards, high density, 1 000 episodes per shield mode (4 rewards x 5 runs x 50): "
    "crash types", "; ".join(parts), "results/full/failures.csv")
m = dd[(dd.test_density == "medium") & (dd.shield_test.astype(str) == "False") & (dd.used == "lane_change_conflict")]
add("S14", "Double DQN, main rewards, medium, no shield: lane-change crashes and how many hit a car behind",
    f"{len(m)} lane-change crashes; partner rear {(m.crash_partner == 'rear').sum()} "
    f"({pct((m.crash_partner == 'rear').mean())})", "results/full/failures.csv")

# S15: E5, Double DQN and PPO hyper-parameter variants (reward C, 3 seeds, no shield)
r5 = runs[(runs.kind == "run") & (runs.reward == "C") & (runs.density == "medium") & (runs.shield_train == "none")
          & (runs.obs == "kinematics") & ~runs.shield_test]
for algo in ("ddqn", "ppo"):
    x = r5[r5.algo == algo]
    seeds = sorted(x[x.variant != "default"].seed.unique())
    parts = []
    for d in ("medium", "low"):
        y = x[(x.test_density == d) & x.seed.isin(seeds)]
        g = y.groupby("variant").agg(c=("collision_rate", "mean"), v=("mean_speed", "mean"))
        parts.append(f"{d} (seeds {', '.join(f's{int(s)}' for s in seeds)}): "
                     + ", ".join(f"{k} {pct(t.c)} {t.v:.1f} m/s" for k, t in g.iterrows()))
    add("S15" + algo[0], f"E5, {algo}, reward C, no shield: collision rate and speed per variant (mean over the same seeds)",
        " // ".join(parts), f"results/full/eval/final/{algo}__C__medium__none__*__kinematics__s*.csv")

# S16: Double DQN default, no shield, high density: final vs select seed set (mean of 5 runs)
vals = []
for s in ("final", "select"):
    x = runs_of("ddqn", ["default"], "high", False, per_run(ev[s], cfg))
    vals.append(f"{s} {pct(x.collision_rate.mean())}")
add("S16", "Double DQN default, high density, no shield: collision rate on the two evaluation seed sets "
    "(mean of 5 runs)", "; ".join(vals), "results/full/eval/{final,select}/ddqn__default__*")

# S17: E5 per seed, with the IQM and bootstrap interval of each variant (reward C, no shield)
for algo in ("ddqn", "ppo"):
    for d in DENS:
        x = r5[(r5.algo == algo) & (r5.test_density == d)]
        parts = []
        for v, t in x.sort_values("seed").groupby("variant"):
            q = summarize(t.collision_rate.to_numpy(dtype=float))
            parts.append(f"{v}: {'/'.join(f'{100 * c:.0f}' for c in t.collision_rate)}% "
                         f"(IQM {pct(q['iqm'])} [{100 * q['ci_low']:.1f}; {100 * q['ci_high']:.1f}])")
        add(f"S17{algo[0]}-{d}", f"E5, {algo}, reward C, {d} density, no shield: collision rate of each seed "
            "(s0 first), IQM and 95% bootstrap interval", "; ".join(parts),
            f"results/full/eval/final/{algo}__C__medium__none__*__kinematics__s*.csv")

# S18: agents trained with the shield, tested without it (medium density): share of crashes during a lane change
parts = []
for algo in ("ddqn", "ppo"):
    for mode in ("shield", "shield_pen"):
        h = f[(f.kind == "run") & f.subject.str.startswith(f"{algo}__default__medium__{mode}__default__kinematics__s")
              & (f.test_density == "medium") & (f.shield_test.astype(str) == "False")]
        parts.append(f"{algo} {mode}: {len(h)} crashes, lane_change_conflict "
                     f"{pct((h.used == 'lane_change_conflict').mean())}")
add("S18", "E4b, tested without the shield, medium density, 5 runs x 50 episodes: crash type", "; ".join(parts),
    "results/full/failures.csv")

# S19: mean speed in the six test conditions (mean of 5 runs; baselines: 50 episodes)
for algo in ("ddqn", "ppo"):
    parts = []
    for w in MAIN4:
        cells = [f"{runs_of(algo, [w], d, s).mean_speed.mean():.1f}" for s in (False, True) for d in DENS]
        parts.append(f"{w} {' / '.join(cells[:3])} | {' / '.join(cells[3:])}")
    add("S19" + algo[0], f"{algo}: mean speed (m/s) at low / medium / high density, without | with shield, mean of 5 "
        "runs", "; ".join(parts), f"results/full/eval/final/{algo}__{{default,A,B,C}}__*")
parts, crash = [], []
for name in ("random", "idle", "ttc_rule", "slower"):
    b = base(name)
    v = [b[(b.test_density == d) & (b.shield_test == s)] for s in (False, True) for d in DENS]
    parts.append(f"{name} {' / '.join(f'{t.mean_speed.mean():.1f}' for t in v[:3])} | "
                 f"{' / '.join(f'{t.mean_speed.mean():.1f}' for t in v[3:])}")
    crash.append(f"{name} {' / '.join(f'{100 * t.crashed.mean():.0f}' for t in v[:3])} | "
                 f"{' / '.join(f'{100 * t.crashed.mean():.0f}' for t in v[3:])}")
add("S19b", "baselines: mean speed (m/s) at low / medium / high density, without | with shield, 50 episodes",
    "; ".join(parts), "results/full/eval/final/baseline__*.csv")
add("S19c", "baselines: collision rate (%) at low / medium / high density, without | with shield, 50 episodes",
    "; ".join(crash), "results/full/eval/final/baseline__*.csv")

# S20: E2 speed per collision weight, and share of FASTER actions of the main runs (medium, no shield)
for algo in ("ddqn", "ppo"):
    g = runs_of(algo, e2, "medium", False).groupby("reward").mean_speed.mean()
    order = sorted(e2, key=lambda w: abs(cfg.rewards[w].weights.get("collision", 0.0)))
    fa = runs_of(algo, MAIN4, "medium", False).groupby("reward").act_share_FASTER.mean()
    add("S20" + algo[0], f"{algo}, medium, no shield, mean of 5 runs: speed per collision weight (E2); share of FASTER "
        "per reward (E1)", "; ".join(f"{w} {g[w]:.1f} m/s" for w in order) + " // "
        + "; ".join(f"{w} {pct(fa[w])}" for w in MAIN4), "results/full/eval/final/" + algo + "__*")

# S21: sanity checks 2 and 3 of Knox et al. (2023), computed from the reward weights only
#   slow = 40 safe steps at 20 m/s; goal = 40 safe steps at 30 m/s (1.2 km); crash = 19 such steps, then a crash
N, KM_STEP, GAMMA = 40, 0.03, 0.9
base_env = cfg.env_config("medium")
for name, spec in cfg.rewards.items():
    if spec.kind == "env":
        w = {"speed": base_env["high_speed_reward"], "right_lane": base_env["right_lane_reward"],
             "collision": base_env["collision_reward"]}
        mode = "affine01"
    else:
        w, mode = dict(spec.weights), spec.normalize
    fast = _combine(w, {"speed": 1.0, "progress": 1.0, "right_lane": 1.0}, mode)
    slow = _combine(w, {"speed": 0.0, "progress": 2 / 3, "right_lane": 1.0}, mode)
    hit = _combine(w, {"speed": 1.0, "progress": 1.0, "right_lane": 1.0, "collision": 1.0, "ttc": 1.0}, mode)
    g_slow, g_goal, g_crash = N * slow, N * fast, 19 * fast + hit
    first = next((k for k in range(1, N + 1) if (k - 1) * fast + hit > g_slow + 1e-9), None)
    text = (f"G(slow) {g_slow:.1f}; G(goal) {g_goal:.1f}; G(crash halfway) {g_crash:.2f}; "
            f"prefers a crash to driving slowly from second {first}; ")
    if g_slow > g_crash:
        q = (g_slow - g_crash) / (g_goal - g_crash)
        text += f"accepted crash share {pct(1 - q)}; {1.2 * (q / (1 - q) + 0.5):.2f} km per crash; "
    # hazard h per step at which driving fast for ever is worth as much as driving slowly for ever (gamma 0.9)
    v = slow / (1 - GAMMA)
    h = (fast - v * (1 - GAMMA)) / (fast - hit + GAMMA * v)
    text += f"{KM_STEP / h:.1f} km per crash with gamma 0.9"
    add(f"S21-{name}", f"reward {name}: undiscounted returns of three trajectories and accepted crash risk", text,
        "configs/rewards.yaml, configs/env.yaml")

# S22: size of the crash table and its labels
done = f[f.category.str.strip() != ""]
add("S22", "failures.csv: crash episodes, labelled rows (watched on video) and agreement with the suggested label",
    f"{len(f)} crashes; {len(done)} labelled ({', '.join(f'{k} {v}' for k, v in done.category.value_counts().items())}); "
    f"{int((done.category == done.suggested).sum())} agree", "results/full/failures.csv")

# S23: the same shield behind a random policy and behind the learned policies (range over the four rewards of the run means)
def cells(tables, d):
    g = [t[(t.test_density == d) & t.shield_test] for t in tables]
    text = []
    for col, k, fmt, unit in (("crashed", 100, ".1f", "%"), ("mean_speed", 1, ".1f", " m/s"), ("progress", 1, ".0f", " m")):
        v = [k * t[col].mean() for t in g]
        lo, hi = f"{min(v):{fmt}}", f"{max(v):{fmt}}"
        text.append((lo if lo == hi else f"{lo}-{hi}") + unit)
    return f"{d} {', '.join(text)}"


add("S23r", "random policy with the shield: collisions, speed, distance (final, 50 episodes per density)",
    "; ".join(cells([base("random")], d) for d in DENS), "results/full/eval/final/baseline__random.csv")
for algo in ("ddqn", "ppo"):
    per_reward = [pd.concat([episodes(algo, [w], d, True, "final") for d in DENS]) for w in MAIN4]
    add("S23" + algo[0], f"{algo}, trained without the shield, tested with it: collisions, speed, distance (range over the "
        "four rewards, mean of 5 runs)", "; ".join(cells(per_reward, d) for d in DENS),
        f"results/full/eval/final/{algo}__{{default,A,B,C}}__medium__none__*")

table = pd.DataFrame(rows)
table.to_csv(OUT.with_suffix(".csv"), index=False, lineterminator="\n")
with open(OUT.with_suffix(".md"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("# Table S: supplementary numbers for the report\n\nWritten by `report/supplementary.py` from "
             "`results/full` and `configs/`; not part of the pre-registered decision rules.\n\n")
    fh.write(table.to_markdown(index=False))
    fh.write("\n")
print(table.to_string(index=False, max_colwidth=400))
