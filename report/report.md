<!--
NOTES FOR WHOEVER REWRITES THIS FILE (a person or an AI assistant). They do not show on GitHub.
- This file is self-contained: every number, table and claim needed for the final report is here. Do not add numbers
  that are not in it, and do not round further than it does.
- The source of each number is in parentheses: (T1) = figures/full/T1.csv, (F5) = figures/full/F5.png,
  (S7) = row S7 of report/supplementary.csv, (D4) = entry D4 of the project's design log, a working note that is not published.
- Two summary statistics are used. Tables marked "IQM" and tables marked "mean" differ slightly for the same cell
  (for example Double DQN default at medium density: IQM 16.7 %, mean 16.8 %). Keep the label with the number.
- Keep both the verdict of each pre-registered rule and the observed trend. "Rejected" means that the strict rule
  failed, not that the effect is absent.
- Keep these hedges: E3b, E4b, E5 and E6 are exploratory; E5 and E6 have 3 seeds; mechanisms marked "inference" were
  not tested; tables R1 and R2 were added after seeing the results; "appears new" only means "not found in the 79
  papers read".
- Figures: figures/full/F0.png to F8.png (PDF versions next to them).
-->

# Reward shaping or a safety shield? Double DQN and PPO for highway driving

**Project:** Safe and Efficient Autonomous Driving with Deep Reinforcement Learning (RLOC, M2)
**Environment:** `highway-v0`, highway-env 1.12.2
**Code:** <https://github.com/nhantpv/SIA_RL_Project> (this project), <https://github.com/nhantpv/highway_gpu> (GPU training)

## Abstract

A driving policy learned by reinforcement learning can be made safer in two ways: implicitly, by changing the reward, or
explicitly, by a *shield* that checks every action before it is executed. We compare the two on `highway-v0` with our own
implementations of Double DQN and PPO, under the same training budget: four reward functions, five collision weights, three
traffic densities and five seeds, 149 training runs of 200,000 steps in total. Hypotheses and decision rules were written
before the results. The shield, built from time-to-collision and time-headway rules and switched on only at test time, brings
eight very different policies to the same low collision range: 0.8–4.4 % at the training density, against 4.8–27.2 % without
it. Much of this safety comes from the shield itself: a *random* policy behind it crashes in 6 % of episodes at that density,
and no learned policy with the shield differs from it beyond noise. The reward does not bring the policies to a common low
level. With Double DQN, a collision weight 20 times larger makes the car slower but not safer;
with PPO, a larger weight helps only up to a point. The shield has a price: Double DQN loses most of its speed advantage, and
14.0–20.8 % of episodes at high density still end in a crash. Agents trained *with* the shield depend on it: without it they
crash in 80–99 % of episodes at the training density. A higher return does not mean safer driving when the two algorithms are
compared. PPO is most dangerous in traffic *lighter* than its training traffic, a result we could not explain.

## 1. Introduction

A learned driving policy must be fast and must avoid collisions. What it learns depends strongly on the reward, on the
exploration strategy and on the algorithm. The assignment points out that a large collision penalty does not, by itself,
guarantee collision avoidance. Safety can enter a policy *implicitly*, through the reward, or *explicitly*, through a layer
that checks each action before execution.

This report asks one question:

> **With the same training budget, is the safety obtained by reward design as good and as robust as the safety obtained from
> an explicit shield, and is the answer the same for Double DQN and PPO?**

It is split into four sub-questions:

- **RQ1.** Does changing the reward change the behaviour, or only the score?
- **RQ2.** Does a policy stay safe at a traffic density it was not trained on?
- **RQ3.** How many collisions does the shield prevent, and how much speed does it cost?
- **RQ4.** How do Double DQN and PPO differ in convergence, stability, cost and sensitivity to the reward?

Contributions:

1. Our own Double DQN and PPO, compared with the same budget over 4 rewards, 3 densities and 5 seeds (149 runs of
   200,000 steps), with five hypotheses and their decision rules written before the results.
2. A controlled comparison of safety from the reward and safety from a shield on the *same* trained policies: the shield is
   switched on and off at test time.
3. Evidence that a shield based only on time-to-collision is almost useless with coarse meta-actions and needs a
   time-headway rule, tested with a random policy.
4. A controlled measurement of how much agents depend on the shield they were trained with, for two algorithms, with and
   without an intervention penalty.

### 1.1 Where each requirement of the assignment is answered

| Requirement | Section |
|---|---|
| Problem formulation: observation, actions, termination, reward components | 3 |
| Algorithms and implementation | 4 |
| Experimental protocol | 5 |
| Reference performance of a random policy and simple baselines | 6.1 |
| 1. Value-based versus policy-based learning | 6.2, 6.8 |
| 2. Learning curves and variability across seeds | 6.2 |
| 3. Driving efficiency | 6.3 |
| 4. Safety | 6.3, 6.6 |
| 5. Reward design | 6.4 |
| 6. Traffic density | 6.5 |
| 7. Hyper-parameter sensitivity | 6.7 |
| 8. Qualitative behaviour, videos | 6.9 |
| 9. Computational efficiency | 6.8 |
| 10. Critical discussion, limitations, extensions | 7, 8, 9 |
| Source code and instructions for reproduction | 10 |

## 2. Related work

**Reinforcement learning for highway decisions.** Kiran et al. (2022) and Li et al. (2026) survey reinforcement learning for
autonomous driving. highway-env (Leurent 2018) is a common test bed for choosing lane and speed. Both the DQN and the PPO
families have been used for lane changes (Mirchevska et al. 2018; Ye et al. 2020; Lv et al. 2022; Lamei and Haeri 2025). Hoel,
Wolff and Laine (2018) use Double DQN for speed and lane changes on a highway. Park et al. (2025) compare DQN and PPO on
highway-env at several densities, the setting closest to ours: at density 1.0, DQN is the fastest but crashes in 34 % of
episodes, against 23 % for PPO; at density 2.0 the order is reversed.

**Reward design.** Knox et al. (2023) propose eight sanity checks for reward functions and show that most published driving
rewards rank trajectories differently from people: 7 of 9 prefer a trip that crashes halfway to standing still, and none
demands safer driving than a drunk teenager. Abouelazm et al. (2024) survey the rewards in use. Booth et al. (2023) warn that
tuning a reward by trial and error fits it to one algorithm. The literature disagrees on the effect of the collision penalty.
Chen et al. (2023) and Kamran et al. (2022) both find that a large enough penalty almost removes collisions, although the
test of Chen et al. appears to have been run with their safety supervisor active. In Kamran et al., a weight of 100 gives 0 %
collisions in all three merging configurations, at the price of much slower driving (episodes of 60–79 s instead of about 48 s).

**Shields and safety layers.** Alshiekh et al. (2018) introduce shielding for reinforcement learning. Mirchevska et al. (2018)
and Krasowski, Wang and Althoff (2020) use a safety layer for lane changes on highways; in the latter, agents trained with the
layer crash in 23–27 % of episodes once it is removed. Krasowski et al. (2023) review and compare provably safe methods.
Constrained reinforcement learning, such as PPO-Lagrangian, is another route (Kamran et al. 2022; Gao et al. 2024);
Section 4.4 explains why we do not use it.

**Evaluation.** Henderson et al. (2018) show that results vary strongly with the seed: two groups of 5 seeds with the same
hyper-parameters can differ significantly. Agarwal et al. (2021) recommend the interquartile mean (IQM) with bootstrap
intervals. Colas et al. (2018) discuss how many seeds a comparison needs.

## 3. Problem formulation

The task is a Markov decision process with partial observations.

- **Environment.** `highway-v0` of highway-env 1.12.2 (gymnasium 1.4.0): a one-way, four-lane highway. The other vehicles
  follow the IDM car-following model and the MOBIL lane-change model; they do not learn. The full configuration is in
  `results/env_config.json`.
- **Observation.** `Kinematics`: a 5 × 5 matrix with the controlled car (*ego*) and the four nearest vehicles, each with five
  features (presence, x, y, vx, vy). The other vehicles are given relative to the ego. The matrix is flattened to 25 numbers.
  The policy does not see vehicles more than 10 m behind it (`see_behind=False`).
- **Actions.** `DiscreteMetaAction`: `LANE_LEFT`, `IDLE`, `LANE_RIGHT`, `FASTER`, `SLOWER`. We measured what each action does
  (`results/action_semantics.json`). The target speed has only three levels, 20, 25 and 30 m/s, so **the ego cannot drive
  slower than 20 m/s**. From 25 m/s, one `FASTER` brings the car to 29.1 m/s after one second.
- **Time.** One decision per second, 15 simulation steps between two decisions, episodes of 40 s, so at most 40 decisions.
- **Termination.** `terminated` when the ego crashes; the value of the next state is then 0. `truncated` after 40 s; the
  algorithms then still use the estimated value of the last state. Both implementations make this distinction and have tests
  for it. A crash is the only way to end early, so the share of episodes completed without premature termination equals the
  share of collision-free episodes.
- **Reward.** The default highway-env reward and three custom rewards (Section 4.3). The discount factor is γ = 0.9, a horizon
  of about 10 s.
- **Traffic density.** Low (`vehicles_density` 0.5, 30 vehicles), medium (1.0, 45 vehicles) and high (1.25, 70 vehicles). All
  runs train at medium density, except experiment E3b; all are tested at the three densities.

![Agent, shield and environment](../figures/full/F0.png)

*Figure F0. The agent chooses a meta-action. The shield, when it is on, may replace the action before the environment executes
it. The environment returns the observation and the reward.*

| Component | Options considered | Choice | Reason |
|---|---|---|---|
| Observation | Kinematics, OccupancyGrid, grayscale images, TTC grid | Kinematics | Small and fast to learn. OccupancyGrid is tested in E6. The TTC grid would duplicate the quantity we measure |
| Action | Discrete meta-actions, continuous | Discrete, 5 actions | Double DQN needs discrete actions. With a shared action set, both algorithms solve the same problem and the shield applies in the same way |
| Reward | Tune the built-in weights, write our own | Our own, normalised to [0, 1] | The built-in reward has no TTC term, and its lane-change parameter is used nowhere in the source code |
| High density | 1.5, 1.25 | 1.25 | At 1.5, a car that only slows down already crashes in 42 % of episodes (D1, `results/calib/measure/k1_density.csv`) |

## 4. Methods

### 4.1 Double DQN

The Q-network is fully connected, with two hidden layers of 256 units and ReLU activations. The target (van Hasselt et al.
2016) uses the online network to *select* the next action and the target network to *evaluate* it:

$$y = r + \gamma\,(1 - d)\,Q_{\bar\theta}\big(s', \arg\max_{a'} Q_\theta(s', a')\big)$$

where d = 1 if the episode ended with a crash and d = 0 if only the time ran out. The loss is the Huber loss and the optimiser
is Adam. The main mechanisms are:

- experience replay with a buffer of 50,000 transitions and batches of 64;
- a target network, synchronised every 500 steps;
- ε-greedy exploration, with ε decreasing linearly from 1.0 to 0.05 over the first 30,000 steps;
- learning from step 1,000, with 4 gradient updates per environment step;
- learning rate 5·10⁻⁴, gradient norm clipped at 10.

### 4.2 PPO

The actor and the critic are separate networks, each with two hidden layers of 256 units and Tanh activations. After every
rollout of 512 steps, advantages are estimated with GAE (Schulman et al. 2016), λ = 0.95. The value of the state after a crash
is 0; at a time limit, the estimated value of the last state is still used. The objective (Schulman et al. 2017) has three
parts: the clipped policy term with clip range 0.2, the squared error of the critic with coefficient 0.5, and an entropy bonus
with coefficient 0.01. Each rollout is used for 10 epochs with minibatches of 64; advantages are
normalised in each minibatch. The optimiser is Adam, learning rate 3·10⁻⁴ and gradient
norm clipped at 0.5.

Both implementations had to solve CartPole and pass unit tests before running on the highway. For example, tests check that the
Double DQN target selects and evaluates with the right networks, and that the PPO probability ratio is 1 at the first update.
The project has 278 automated tests. All hyper-parameters are in Appendix A (T6).

### 4.3 Reward functions

The default reward is r = (−1·collision + 0.1·right lane + 0.4·speed + 1)/1.5, where *speed* grows linearly from 0 at 20 m/s to
1 at 30 m/s. The custom rewards are weighted sums of six terms, each in [0, 1]:

- `speed`: speed, scaled as above;
- `progress`: distance driven in the step divided by 30 m;
- `collision`: 1 if the ego crashed in this step;
- `ttc`: (2.0 − TTC)/2.0 when the time-to-collision with the car in front is below 2.0 s, otherwise 0;
- `lane_change`: 1 if the ego changed lane;
- `speed_change`: 1 if the target speed changed.

| Reward | speed | progress | collision | ttc | lane_change | speed_change | Role in the assignment |
|---|---|---|---|---|---|---|---|
| A | 1.0 | 0.5 | −1 | | | | Efficiency |
| B | 0.3 | | −5 | −0.5 | −0.1 | | Safety |
| C | 0.6 | | −2 | −0.2 | −0.05 | −0.05 | Balanced |

Each reward is mapped to [0, 1] by a linear transformation (`affine01`), the convention of the default reward, so that returns
can be compared. Four variants, `C_wc0.5`, `C_wc1`, `C_wc5` and `C_wc10`, change only the collision weight of C (−2) to −0.5,
−1, −5 and −10; experiment E2 uses them. Every evaluation episode is scored with the four rewards, whatever reward the policy
was trained on, so that returns are compared on the same scale.

The normalisation has a side effect that matters later (T5). A slow, safe step earns 0.67 of the maximum with the default
reward, 0.53 with A, 0.79 with C and 0.95 with B. Raising the collision weight of C from 2 to 10 raises this share from 0.79 to
0.94. Under `affine01`, a heavier collision penalty therefore also weakens the incentive to drive fast.

### 4.4 Shield

The shield reads the true state of the simulation and applies three rules, in this order, before the action is executed. It uses
the *time-to-collision* (TTC: the time until the two cars collide if both keep their speed) and the *time headway* (THW: the
gap to the car in front divided by the ego speed).

1. **Lane change.** If the TTC with the front or rear car in the target lane is below 2.0 s, or the gap is below 10 m, the action
   becomes `IDLE`.
2. **Acceleration.** If the action is `FASTER` and the TTC or the THW with the car in front is below 2.0 s, the action becomes
   `IDLE`.
3. **Emergency braking.** If the TTC with the car in front is below 1.0 s, or the THW is below 1.0 s, the action becomes
   `SLOWER`. The THW condition does not cancel a lane change that passed rule 1, because the lane change is then the way out.

The same 2.0 s threshold is used by the `ttc` reward term, the shield and the near-collision metric, so a difference between the
two mechanisms cannot come from two definitions of danger. The thresholds are in the usual range: 1.5–3 s for TTC (Lu et al.
2021), 2 s for the headway (Vogel 2003; Mahmud et al. 2017).

**The headway rules were added after calibration (D2).** With TTC rules only, a random policy behind the shield still crashed in
84 % of episodes at medium density, against 92 % without a shield. The TTC is infinite whenever the ego is not closing in on
the car in front, so the shield allowed acceleration at any distance; when the TTC finally dropped, `SLOWER` was too weak. With
the headway rules this figure fell to 0 % on the calibration seeds (`results/calib/measure/k2_shield_ttc_only.csv`,
`k2_shield.csv`).

The shield is used in two ways:

- **Main experiment.** Policies are trained without a shield; the shield is only switched on at test time. The same policy is
  measured with and without it.
- **E4b.** The agent is trained while the shield intervenes. The stored action is the one the agent *proposed*, for both
  algorithms: the PPO probability ratio is only valid for actions sampled from the policy, and Double DQN follows the same
  convention so that the two do not differ on this point. There are two modes: no penalty (`shield`) and −0.1 for each
  intervention (`shield_pen`).

We did not use constrained reinforcement learning (such as PPO-Lagrangian) as the explicit mechanism. It fits PPO naturally but
not Double DQN, so algorithm and safety mechanism would be confounded. The shield sees only the action and the state, and is
identical for both algorithms.

## 5. Experimental protocol

| Code | Content | New runs |
|---|---|---|
| E0 | Four baselines: `random`; `idle` (always `IDLE`); `slower` (always `SLOWER`); `ttc_rule` (hand-written rule based on TTC and THW, no lane changes) | 0 |
| E1 | 2 algorithms × 4 rewards × 5 seeds | 40 |
| E2 | 2 algorithms × 4 new collision weights of C × 5 seeds; weight 2 comes from E1 | 40 |
| E3 | Models of E1 tested at three densities | 0 |
| E3b | Reward C trained on mixed density (each episode draws a density at random), 2 algorithms × 5 seeds | 10 |
| E4 | Models of E1 tested with the shield | 0 |
| E4b | Default reward, trained with the shield, 2 algorithms × 2 modes × 5 seeds | 20 |
| E5 | Reward C, one hyper-parameter changed at a time, 3 seeds: learning rate (10⁻⁴, 10⁻³), γ (0.8, 0.99), ε decay of Double DQN (10,000 and 50,000 steps), clip range of PPO (0.1, 0.3) | 36 |
| E6 | Double DQN, reward C, OccupancyGrid observation, 3 seeds | 3 |
| TIMING | One run per algorithm, alone on a laptop, to measure time | 2 |

**Budget and tuning.** Both algorithms have the same number of environment steps (200,000 per run), the same network size and the
same number of tuning candidates: three each. A candidate was accepted only if its mean return over the last third of the
learning curve beat the default by more than 15 %, on one seed. Double DQN took the candidate with 4 updates per step (+32.6 %);
PPO kept its defaults, because no candidate was better (D4, D5). The criterion did not use the collision rate, which is the
quantity to be explained.

**Number of steps.** The rule, written in advance, was to take the smallest of 100,000, 120,000 and 150,000 steps at which all six
pilot runs were already close to their state at 200,000 steps (collision rate within 10 points, speed within 1 m/s, same safety
order of the rewards). None passed, so every run has 200,000 steps (D6), about 29.8 million environment steps for the 149 runs.

**Evaluation.** Each model is tested on 50 episodes in each of 6 conditions (3 densities × shield off or on). The policy is greedy
and is not updated. We use the weights of the last training step, not the best checkpoint. Five disjoint seed sets are used for
training (0–4), reported results (`final`, from 1,000,000), learning curves, choice of the headline configuration (`select`) and
calibration.

**Metrics.**

- *Safety:* collision rate (% of episodes), collision-free episodes, steps with TTC < 2.0 s per 100 steps (near-collisions, also
  computed at 1.5 s and 3.0 s), minimum TTC.
- *Efficiency:* mean speed, distance driven.
- *Behaviour:* lane changes, lane changes reversed within 3 steps, share of each action, shield interventions per 100 steps.
- *Cost:* training time, time to choose an action.

All metrics and rewards are computed from the same record of the simulation state after each step.

**Statistics.** The unit is the run: each run gives one value, the mean of its 50 episodes. We report the IQM (mean of the middle
50 % of values) with 95 % bootstrap intervals (10,000 resamples). Comparisons of the same runs in two conditions use paired
differences; comparisons of two groups of runs use a two-sample bootstrap and the Mann–Whitney test. Baselines have no training
seed, so they get Wilson intervals over 50 episodes. Intervals are written in square brackets.

**Hypotheses.** They were written on 4 December 2026, before any code. The decision rules were fixed and coded before the main
runs (three of them were revised after calibration, see Section 8). A hypothesis must hold for *every* (algorithm, reward) pair:

| Code | Statement | Supported when |
|---|---|---|
| H1a | A heavier collision penalty lowers collisions and speed | For both algorithms, the intervals of the Spearman correlations of the weight with collisions and with speed are entirely below 0 |
| H1b | A higher return is not necessarily safer | At least one pair of configurations where the one with the higher return crashes more, with both intervals excluding 0 |
| H2 | Policies trained at medium density crash clearly more at high density | For every pair, the increase exceeds the increase of the `slower` baseline (the *floor*) |
| H3a | The shield keeps collisions low, lower than reward B does | (i) the shield lowers collisions at medium and high density for every pair; (ii) default and A with the shield are safer than B without it |
| H3b | The shield has a price that grows with density | The intervention rate rises from low to high density for every pair |
| Q4 | How do the two algorithms differ? | Open question, descriptive |

**Hardware.** On the laptop, the full matrix would have taken about 43–46 days. The 149 runs were therefore trained on Kaggle (two
T4 GPUs) with `highway_gpu`, our PyTorch rewrite of `highway-v0` and of the project wrapper that trains many runs in one batch.
Its simulation is bit-for-bit identical to highway-env on the same machine, checked on 72 full episodes. The network updates are
not bit-identical, because batched matrix products add in another order, so a GPU run is another sample of the same procedure.
All evaluations ran on the laptop (Intel Core i7-6820HQ, 24 GB RAM, Windows 10) with the original highway-env and the frozen code.
Re-evaluating 8 models on the CPU gave exactly the numbers recorded on the GPU.

## 6. Results

Unless stated otherwise, results are at medium density, without the shield, on the `final` seeds.

### 6.0 Headline configurations

**With the shield, the learned policies beat a hand-written driving rule on collisions; without it they do not.** The headline
configurations were chosen on the separate `select` seeds by a rule fixed in advance: among the rewards at least as fast as
`ttc_rule`, take the one with the fewest collisions; if none is that fast, consider all of them (T0; IQM).

| Configuration | Collisions | Speed (m/s) | Compared with `ttc_rule` |
|---|---|---|---|
| `ttc_rule` | 10 % [4.3; 21.4]* | 22.4 | – |
| Double DQN, B, no shield | 20 % [6.0; 30.7] | 28.5 | 28 % faster, twice the collisions |
| PPO, A, no shield | 26 % [16.7; 39.3] | 23.0 | 3 % faster, 2.6 times the collisions |
| Double DQN, B, shield | 4.7 % [0.7; 7.3] | 23.0 | 3 % faster, 53 % fewer collisions |
| PPO, C, shield | 4.0 % [1.3; 5.3] | 21.7 | 3 % slower, 60 % fewer collisions |

*\* Wilson interval over 50 episodes.*

With the shield, Double DQN is better than the rule on both estimates, but the collision intervals still overlap. This advantage
cannot be credited to learning alone: a random policy behind the same shield does not crash more than the rule either (3 crashes in
50 episodes against 5, at 21.7 m/s; Section 6.6). PPO with A was
selected because it is the only PPO reward that reaches the required speed, not because it is the safest.

### 6.1 Baselines

**A random policy crashes in almost every episode; a car that only slows down is safe but slow** (T1).

| Baseline | Collisions | Speed (m/s) | Distance (m) |
|---|---|---|---|
| `random` | 94 % [83.8; 97.9] | 24.0 | 379 |
| `idle` | 98 % [89.5; 99.6] | 24.2 | 493 |
| `slower` | 2 % [0.4; 10.5] | 20.0 | 789 |
| `ttc_rule` | 10 % [4.3; 21.4] | 22.4 | 842 |

`slower` defines the *collision floor*, the collision rate of a car that only slows down: 0 / 2 / 12 % at low / medium / high density
(T0). It is not zero at high density because the ego cannot go below 20 m/s. The floor is a reference, not a lower bound: a policy
that changes lanes can do better.

### 6.2 Double DQN versus PPO: convergence, stability, final performance (comparisons 1 and 2)

**PPO reaches its final return sooner. Double DQN reaches a higher return and speed, but crashes more.**

![Learning curves](../figures/full/F1.png)

*Figure F1. Default reward. Left: return of the training episodes, with exploration. Middle and right: collision rate and speed of
the greedy policy, measured every 10,000 steps on 10 separate episodes. Lines: IQM of 5 seeds; bands: 95 % intervals.*

- **Convergence.** On training episodes, PPO rises fast and levels off at about 27. Double DQN starts lower because it explores,
  passes PPO around step 40,000 and levels off at about 30–31 (F1). The greedy policy reaches 90 % of its final return at the
  10,000-step mark with PPO and at the 40,000-step mark with Double DQN (T3).
- **Stability during training.** The return is flat from about step 60,000, but the collision rate keeps moving until the end
  (F1): a stable return does not mean a stable level of safety. The learning-curve episodes are harder than the `final` ones, so
  the curves show trends, not levels.
- **Variability across seeds.** Double DQN with B varies most. The standard deviation of its speed across seeds is 3.2 m/s, against
  0.15–0.70 m/s for every other configuration (T1). One run drives at 21.6 m/s and crashes in 2 % of episodes; the other four drive
  at 28.0–29.5 m/s and crash in 14–32 % (S7).

**Final performance** (Q4; IQM; two-sided Mann–Whitney test on 5 runs per side):

| Reward | Speed, Double DQN | Speed, PPO | p | Collisions, Double DQN | Collisions, PPO | p |
|---|---|---|---|---|---|---|
| default | 29.3 | 21.3 | 0.008 | 16.7 % | 5.3 % | 0.023 |
| A | 29.6 | 23.0 | 0.008 | 19.3 % | 26.0 % | 0.14 |
| B | 28.5 | 20.8 | 0.016 | 20.0 % | 3.3 % | 0.11 |
| C | 29.3 | 21.9 | 0.008 | 22.0 % | 6.0 % | 0.008 |

Double DQN is faster with every reward. It crashes significantly more with the default reward and with C; A and B are inconclusive.
With 5 runs per side the smallest possible p-value is 0.008, and there is no correction for multiple tests: after a Bonferroni
correction for 8 tests, none stays below 0.05.

### 6.3 Driving efficiency and safety (comparisons 3 and 4)

**Double DQN drives faster and further but meets far more dangerous situations; PPO is cautious, except with reward A**
(T1; IQM of 5 runs).

| Configuration | Collisions | Collision-free | Speed (m/s) | Distance (m) | Near-collisions / 100 steps | Lane changes / episode |
|---|---|---|---|---|---|---|
| Double DQN, default | 16.7 % [9.3; 24.7] | 83.3 % | 29.3 | 1,068 | 17.1 | 11.0 |
| Double DQN, A | 19.3 % [16.7; 23.3] | 80.7 % | 29.6 | 1,076 | 16.2 | 12.3 |
| Double DQN, B | 20.0 % [6.0; 30.7] | 80.0 % | 28.5 | 999 | 11.0 | 7.4 |
| Double DQN, C | 22.0 % [16.7; 28.7] | 78.0 % | 29.3 | 1,052 | 13.6 | 8.9 |
| PPO, default | 5.3 % [2.7; 6.0] | 94.7 % | 21.3 | 837 | 0.8 | 1.5 |
| PPO, A | 26.0 % [16.7; 39.3] | 74.0 % | 23.0 | 775 | 3.6 | 2.7 |
| PPO, B | 3.3 % [2.0; 12.7] | 96.7 % | 20.8 | 811 | 0.4 | 0.7 |
| PPO, C | 6.0 % [3.3; 9.3] | 94.0 % | 21.9 | 850 | 0.8 | 1.5 |
| `ttc_rule` | 10 % | 90 % | 22.4 | 842 | 1.7 | 0 |
| `slower` | 2 % | 98 % | 20.0 | 789 | 0.2 | 0 |

- PPO with A is the fastest PPO configuration but covers the shortest distance, because many of its episodes end early.
- The near-collision ranking of the two algorithms does not depend on the threshold: 6.4–10.6 against 0.4–2.5 at 1.5 s, and
  21.8–30.4 against 0.8–6.8 at 3.0 s (T1).
- The minimum TTC of an episode, averaged, is 0.7–0.8 s for Double DQN and 2.3–7.5 s for PPO (T1).

**Collision rate at the three densities, without and with the shield** (%, mean of 5 runs; H3a, S19c):

| Policy | No shield: low | medium | high | Shield: low | medium | high |
|---|---|---|---|---|---|---|
| Double DQN, default | 13.2 | 16.8 | 44.8 | 0.4 | 1.2 | 14.8 |
| Double DQN, A | 10.4 | 19.6 | 51.2 | 0 | 2.4 | 17.6 |
| Double DQN, B | 4.8 | 18.8 | 36.4 | 0 | 4.4 | 17.2 |
| Double DQN, C | 15.6 | 22.4 | 44.0 | 0 | 3.2 | 19.6 |
| PPO, default | 40.8 | 4.8 | 22.0 | 0 | 0.8 | 14.4 |
| PPO, A | 69.6 | 27.2 | 38.4 | 0 | 4.4 | 20.8 |
| PPO, B | 29.6 | 5.6 | 19.6 | 0 | 3.2 | 14.0 |
| PPO, C | 34.8 | 6.0 | 17.6 | 0 | 3.6 | 14.4 |
| `random` | 64 | 94 | 98 | 2 | 6 | 8 |
| `idle` | 38 | 98 | 100 | 0 | 6 | 22 |
| `ttc_rule` | 0 | 10 | 30 | 0 | 10 | 30 |
| `slower` | 0 | 2 | 12 | 0 | 2 | 12 |

**Mean speed in the same conditions** (m/s, mean of 5 runs; S19):

| Policy | No shield: low | medium | high | Shield: low | medium | high |
|---|---|---|---|---|---|---|
| Double DQN, default | 28.4 | 29.3 | 28.5 | 25.3 | 22.5 | 22.0 |
| Double DQN, A | 29.3 | 29.6 | 28.9 | 25.1 | 22.5 | 22.1 |
| Double DQN, B | 26.3 | 27.3 | 26.3 | 24.4 | 22.8 | 22.1 |
| Double DQN, C | 27.4 | 29.2 | 28.3 | 24.8 | 22.8 | 22.2 |
| PPO, default | 25.7 | 21.4 | 20.6 | 24.2 | 21.2 | 20.6 |
| PPO, A | 28.6 | 23.2 | 22.2 | 25.2 | 22.1 | 21.3 |
| PPO, B | 25.0 | 21.0 | 20.5 | 24.1 | 20.9 | 20.3 |
| PPO, C | 27.4 | 21.9 | 21.0 | 25.7 | 21.7 | 20.8 |
| `random` | 24.6 | 24.0 | 23.6 | 23.7 | 21.7 | 21.4 |
| `ttc_rule` | 25.3 | 22.4 | 21.8 | 25.3 | 22.4 | 21.8 |
| `slower` | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 |

### 6.4 Reward design (comparison 5)

**Changing the reward changes PPO's behaviour but hardly changes how safe Double DQN is. A higher return does not mean safer
driving.**

![Speed and collisions for each reward](../figures/full/F2.png)

*Figure F2. Each point is one reward: further right is faster, lower is safer. The lines join the C variants in order of their
collision weight (E2). Bars: 95 % intervals over 5 seeds.*

**The four main rewards (E1).** With Double DQN, collisions range from 16.7 to 22.0 % and all intervals overlap. Reward B, designed
for safety, makes the behaviour less stable across seeds rather than safer. With PPO, reward A stands out: 26.0 % [16.7; 39.3]
against 3.3–6.0 % for the other three. Reward B is not clearly safer than the default (T1).

**H1a, heavier collision penalty (E2): rejected.** Medium density, no shield, mean of 5 runs (S8, S20); correlations over 25 runs per
algorithm (H1a):

| Collision weight | 0.5 | 1 | 2 | 5 | 10 | Spearman correlation with the weight |
|---|---|---|---|---|---|---|
| PPO, collisions (%) | 20.8 | 15.6 | 6.0 | 8.4 | 8.8 | −0.50 [−0.75; −0.30] |
| PPO, speed (m/s) | 22.9 | 22.5 | 21.9 | 21.2 | 20.8 | −0.93 [−0.95; −0.90] |
| Double DQN, collisions (%) | 16.4 | 22.0 | 22.4 | 28.4 | 25.6 | +0.46 [0.06; 0.84] |
| Double DQN, speed (m/s) | 29.7 | 29.5 | 29.2 | 29.2 | 28.1 | −0.89 [−0.96; −0.84] |

- PPO behaves as predicted. Most of the gain lies between weights 0.5 and 2; heavier penalties do not help further.
- Double DQN gets slower but not safer. The positive correlation appears only at medium density; it is close to 0 at low and high
  density (+0.08 and −0.09; S9). The right conclusion is "a heavier penalty does not lower collisions", not "it raises them".
- E2 does not change one factor only: under `affine01`, a larger collision weight also shrinks the speed and TTC terms.

**H1b, return and safety: supported.** When episodes are scored with the default reward, A or C, 12 of the 28 pairs of
configurations have the higher-return side crashing more, with both differences beyond noise. Scored with B, no pair does
(H_verdicts).

- All 12 pairs compare Double DQN with PPO. Within one algorithm the count is 0 of 48.
- The precise conclusion is therefore: *return is not a measure of safety when two policies have different driving styles*. The data
  do not show the same for reward changes within one algorithm.
- Under B, the return measures little more than survival time (T5).

![Return and collisions](../figures/full/F3.png)

*Figure F3. Each panel scores all policies with one reward. If a higher return meant safer driving, the points would go down from
left to right. Bars: 95 % intervals over 5 seeds.*

**Sanity checks of the rewards.** Knox et al. (2023) propose eight checks. Two of them can be computed from the weights alone (S21).
We compare three trajectories: 40 safe steps at 20 m/s ("slow"); 40 safe steps at 30 m/s ("goal", 1.2 km); and 19 fast steps followed by
a crash. From these returns we compute the share of crashing trips at which the reward is indifferent between driving fast and
driving slowly.

| Reward | Return, slow | Return, crash halfway | Prefers a crash to driving slowly from second | Accepted share of crashing trips | Kilometres per crash |
|---|---|---|---|---|---|
| default | 29.3 | 19.3 | 31 | 51.6 % | 1.7 |
| A | 21.3 | 19.6 | 22 | 91.5 % | 0.7 |
| B | 38.0 | 19.1 | 39 | 9.7 % | 11.8 |
| C | 31.7 | 19.2 | 33 | 39.9 % | 2.4 |
| C_wc0.5 | 22.9 | 19.5 | 24 | 83.6 % | 0.8 |
| C_wc1 | 27.4 | 19.4 | 29 | 61.2 % | 1.4 |
| C_wc5 | 35.9 | 19.1 | 37 | 19.5 % | 5.6 |
| C_wc10 | 37.8 | 19.1 | 39 | 10.5 % | 10.8 |

*The return of the "goal" trajectory is 40 for every reward. Returns are not discounted, as in Knox et al.*

- **Every reward accepts far more risk than human drivers.** The most cautious one, B, accepts about one crash per 12 km. Knox et al.
  reach the same conclusion for the 9 published rewards they analyse.
- **A heavier collision weight mostly weakens the incentive to drive fast.** From `C_wc0.5` to `C_wc10`, the gap between a fast and a slow
  step shrinks from 0.43 to 0.06, while the direct cost of the crash step (collision and TTC terms
  together) only grows from 0.50 to 0.94.
- **Other checks.** The TTC and lane-change penalties of B and C are reward shaping without a guarantee on the optimal policy. In A,
  `speed` and `progress` are redundant. No reward accounts for the effect on other vehicles. The default reward and A do not charge for
  lane changes, and Double DQN changes lane and comes back most often with them: 5.8 and 4.8 times per episode, against 1.5 with B and
  2.4 with C (mean of 5 runs; S10).
- These checks were read after the results were known. They are an interpretation, not a filter applied before training.

**Learned policies against trivial ones (R2, added after seeing the results).** Under reward B, always slowing down earns 37.3 points,
more than 4 of the 5 Double DQN runs (mean 35.3) and 2 of the 5 PPO runs (mean 36.8) trained on B. With `C_wc5` and `C_wc10`,
`slower` beats 4 or 5 of the 5 runs of each algorithm. With the default reward and A, every trained run beats `slower`. The heavier the
penalty, the better the trivial policy scores.

### 6.5 Traffic density (comparison 6)

**No policy keeps its level of safety at a density it was not trained on. Double DQN gets worse in denser traffic; PPO gets worst in
lighter traffic** (T2; IQM).

![Collisions by density](../figures/full/F4.png)

*Figure F4. Collision rate by test density. The dashed line is the collision floor.*

| Algorithm, reward | Training density | Test: low | medium | high |
|---|---|---|---|---|
| Double DQN, default | medium | 12.0 % [8.0; 19.3] | 16.7 % [9.3; 24.7] | 43.3 % [38.7; 53.3] |
| Double DQN, A | medium | 10.7 % [4.7; 16.0] | 19.3 % [16.7; 23.3] | 50.0 % [48.0; 56.0] |
| Double DQN, B | medium | 3.3 % [0.7; 10.7] | 20.0 % [6.0; 30.7] | 39.3 % [16.0; 52.0] |
| Double DQN, C | medium | 17.3 % [0.7; 26.0] | 22.0 % [16.7; 28.7] | 44.7 % [31.3; 56.7] |
| Double DQN, C | mixed (E3b) | 3.3 % [0.7; 5.3] | 23.3 % [14.7; 37.3] | 47.3 % [36.0; 57.3] |
| PPO, default | medium | 42.7 % [22.0; 56.7] | 5.3 % [2.7; 6.0] | 21.3 % [14.7; 29.3] |
| PPO, A | medium | 70.7 % [59.3; 80.7] | 26.0 % [16.7; 39.3] | 36.0 % [24.7; 56.0] |
| PPO, B | medium | 30.7 % [17.3; 39.3] | 3.3 % [2.0; 12.7] | 16.0 % [14.0; 30.7] |
| PPO, C | medium | 35.3 % [28.0; 40.7] | 6.0 % [3.3; 9.3] | 17.3 % [14.0; 21.3] |
| PPO, C | mixed (E3b) | 28.7 % [18.7; 32.7] | 8.7 % [2.0; 11.3] | 16.7 % [8.0; 25.3] |

**H2: rejected by the rule.** All eight pairs crash more at high than at medium density, and every interval of the increase is above 0. But
the floor also rises, by 10 points (from 2 to 12 %), and the rule asks every pair to rise by more than that (H2; mean differences):

| Pair | Increase (points) | 95 % interval | Above the floor? |
|---|---|---|---|
| Double DQN, A | 31.6 | [26.4; 36.8] | Yes |
| Double DQN, default | 28.0 | [18.8; 36.4] | Yes |
| Double DQN, C | 21.6 | [11.2; 28.8] | Yes |
| Double DQN, B | 17.6 | [10.0; 27.2] | No: the lower bound equals the floor |
| PPO, default | 17.2 | [10.8; 23.6] | Yes |
| PPO, B | 14.0 | [10.4; 17.6] | Yes |
| PPO, C | 11.6 | [8.4; 15.2] | No |
| PPO, A | 11.2 | [6.8; 15.6] | No |

Five of eight pairs pass. For Double DQN, dense traffic clearly hurts with three of the four rewards. For PPO with A and C, the increase of
the policy cannot be separated from the increase due to the environment.

**PPO at low density.** PPO trained at medium density crashes in 30.7–70.7 % of episodes at low density, more than at high density.
There it chooses `FASTER` in 28–55 % of steps instead of 7–12 %, drives at 25.0–28.6 m/s instead of 21.0–23.2 m/s, and 79 % of its
crashes are rear-end collisions with the car in front (S12). Training on mixed density (E3b) lowers Double DQN's collisions at low density
from 17.3 to 3.3 %, but PPO's only from 35.3 to 28.7 %, with overlapping intervals.

### 6.6 Shield (RQ3)

**Switched on at test time, the shield brings eight very different policies to the same collision range, but it takes most of Double
DQN's speed advantage. Training with the shield creates dependence on it.**

![Shield against reward](../figures/full/F5.png)

*Figure F5. Top: collisions; bottom: speed. Solid: no shield; dashed: with the shield.*

- **Level of safety.** With the shield, the eight policies crash in 0–0.4 % of episodes at low density, 0.8–4.4 % at medium and
  14.0–20.8 % at high density. Without it, the ranges are 4.8–69.6 %, 4.8–27.2 % and 17.6–51.2 % (H3a; means).
- **H3a: rejected by the rule, although the shield lowers collisions in every cell.**
  - Part (i): 15 of the 16 cells at medium and high density improve beyond noise. The failing cell is PPO with B at medium density: 5.6 to
    3.2 %, with an interval of [−6.4; +0.8] points. That policy was already safe, so there was little left to gain.
  - Part (ii): default and A *with* the shield against B *without* it: three cases supported, one (PPO, A) inconclusive, none against.
- **H3b: rejected, in an informative way.** Interventions rise with density for Double DQN but *fall* for PPO (H3b):

| | Interventions / 100 steps: low | high | Speed lost (m/s): low | high |
|---|---|---|---|---|
| Double DQN, four rewards | 22–52 | 57–83 | 1.9–4.2 | 4.2–6.8 |
| PPO, four rewards | 21–47 | 9–28 | 0.9–3.4 | 0.1–0.9 |

  PPO slows down by itself in dense traffic, so the shield has little to block; Double DQN still wants to drive fast. The price of the
  shield depends on the distance between what the policy wants and what the shield allows, not on density alone. Two documents
  written in advance state this rule differently: one rejects when the interval contains 0, the other when the rate does not rise with
  density. We follow the second, because the hypothesis is about an increase. No interval contains 0, but all four PPO pairs fall.

![Shield interventions](../figures/full/F6.png)

*Figure F6. Left: intervention rate by density. Right: reasons for the interventions at medium density.*

- **What the shield stops.** Over 1,000 Double DQN episodes at high density, crashes during a lane change fall from 288 to 13, but rear-end
  crashes do not fall (150 and 160) (S13; crash types are labels suggested by a program, see Section 6.9). Without a lane change, `SLOWER` is
  the only way to avoid the car in front, and it cannot go below 20 m/s. For Double DQN with the default reward and the shield, 101 of 102
  crashes at high density are into the car in front, and in all 101 the last executed action was `SLOWER` (S6).
- **How much comes from the shield alone.** A *random* policy behind the same shield crashes in 6 % of episodes at medium density. At high
  density it crashes in 8 % on the `final` seeds and 24 % on the `select` seeds, 16 of 100 together [10.1; 24.4] (S1, S2), similar to the
  learned policies. None of the 16 comparisons between a learned and a random policy behind the shield (8 policies, medium and
  high density) shows a difference beyond noise, on either set of evaluation seeds (R1). With the default reward, the shield replaces Double DQN's action in 80 % of steps at medium density (S5; mean).

What training adds once the shield is on is therefore small in our data: slightly higher speed and distance at low and medium
density with Double DQN, and no consistent gain at high density (S23; means over episodes, range over the four rewards):

| Policy behind the shield | Low density | Medium density | High density |
|---|---|---|---|
| Random | 2.0 %, 23.7 m/s, 928 m | 6.0 %, 21.7 m/s, 838 m | 8.0 %, 21.4 m/s, 805 m |
| Double DQN | 0–0.4 %, 24.4–25.3 m/s, 975–1,008 m | 1.2–4.4 %, 22.5–22.8 m/s, 884–900 m | 14.8–19.6 %, 22.0–22.2 m/s, 783–803 m |
| PPO | 0 %, 24.1–25.7 m/s, 966–1,026 m | 0.8–4.4 %, 20.9–22.1 m/s, 815–854 m | 14.0–20.8 %, 20.3–21.3 m/s, 751–770 m |

**Training with the shield (E4b).** Default reward, trained and tested at medium density (E4b; IQM):

| Algorithm | Training | Collisions, shield off | Collisions, shield on | Interventions / 100 steps | Speed, shield on (m/s) |
|---|---|---|---|---|---|
| Double DQN | no shield | 16.7 % [9.3; 24.7] | 1.3 % | 81 | 22.5 |
| Double DQN | with shield | 98.0 % [96.7; 99.3] | 4.0 % | 43 | 25.0 |
| Double DQN | with shield, penalty 0.1 | 80.0 % [67.3; 85.3] | 5.3 % | 24 | 25.1 |
| PPO | no shield | 5.3 % [2.7; 6.0] | 0.7 % | 25 | 21.2 |
| PPO | with shield | 97.3 % [92.0; 99.3] | 4.7 % | 64 | 24.6 |
| PPO | with shield, penalty 0.1 | 99.3 % [96.7; 100] | 10.0 % | 31 | 24.3 |

- Agents trained with the shield almost always crash without it, for both algorithms. At high density, without the penalty, the rate is
  99.3 % for both. About 94 % of these crashes at medium density happen during a lane change (245 crashes for Double DQN, 241 for PPO; S18).
- With the shield on, these agents are faster at medium density but less safe at high density: 28.0 % (Double DQN) and 39.3 % (PPO), against
  15.3 % and 14.0 % for agents trained without it.
- The penalty lowers the number of interventions. It reduces the dependence of Double DQN from 98.0 to 80.0 %, but not that of PPO.
- *Mechanism (inference).* The stored action is the proposed one. A dangerous proposal that is blocked never leads to a crash, so the agent
  has no reason to stop proposing it. Alshiekh et al. (2018) argue, without measuring it, that with this scheme the shield must be kept
  after training.

### 6.7 Hyper-parameter sensitivity and observation type (comparison 7)

**In the grid tested, PPO's collisions change with γ and Double DQN's with the learning rate. With 3 seeds per variant, this is an indication,
not a conclusion** (F7, S17; reward C; the default comes from E1 with 5 seeds).

![Hyper-parameter sensitivity](../figures/full/F7.png)

*Figure F7. Collisions and speed at medium density when one hyper-parameter changes.*

Collision rate without the shield (S17; IQM):

| Algorithm | Configuration | Low | Medium | High |
|---|---|---|---|---|
| Double DQN | learning rate 10⁻⁴ | 0 % [0; 0] | 15.3 % [14; 18] | 45.3 % [42; 52] |
| Double DQN | default (5·10⁻⁴) | 17.3 % [0.7; 26] | 22.0 % [16.7; 28.7] | 44.7 % [31.3; 56.7] |
| Double DQN | learning rate 10⁻³ | 10.7 % [2; 24] | 27.3 % [24; 30] | 59.3 % [54; 66] |
| PPO | γ = 0.8 | 59.3 % [58; 60] | 16.0 % [6; 22] | 28.0 % [16; 46] |
| PPO | default (γ = 0.9, learning rate 3·10⁻⁴) | 35.3 % [28; 40.7] | 6.0 % [3.3; 9.3] | 17.3 % [14; 21.3] |
| PPO | γ = 0.99 | 13.3 % [6; 18] | 4.7 % [2; 8] | 14.0 % [12; 18] |
| PPO | learning rate 10⁻³ | 40.7 % [34; 48] | 13.3 % [12; 14] | 17.3 % [12; 22] |

- **PPO and γ** give the clearest signal. At low density, collisions fall steadily as γ grows, and the three intervals are disjoint. With
  γ = 0.99 the car is about 5 m/s slower there (23.0 against 27.9 m/s on the same 3 seeds; S15p). F7 shows medium density only, where this
  effect is not visible.
- **Double DQN and the learning rate.** 10⁻⁴ crashes less than 10⁻³ at all three densities, with disjoint intervals each time. Against the
  default, only 10⁻⁴ at low density is disjoint.
- **PPO with learning rate 10⁻³** crashes more than the default at medium density only.
- **The other variants** (γ and ε decay of Double DQN; learning rate 10⁻⁴ and clip range of PPO) have intervals that overlap the default at every
  density. This means that no difference was detected, not that the algorithms are insensitive.
- An exact permutation test between two groups of 3 seeds cannot give a two-sided p-value below 0.1, and many comparisons are made here
  without correction.

**Observation type (E6).** Double DQN with reward C, 3 seeds, compared with the same 3 seeds of Kinematics (E6; IQM):

| Observation | No shield: low / medium / high | Shield: low / medium / high |
|---|---|---|
| Kinematics | 17 % / 21 % / 46 % | 0 % / 4 % / 23 % |
| OccupancyGrid | 3 % / 35 % / 73 % | 0 % / 4 % / 17 % |

The grid looks worse in dense traffic and better in light traffic; with the shield the two are close. With 3 seeds this is only an indication.

### 6.8 Computational efficiency (comparison 9)

**PPO reaches its final return in fewer environment steps. Double DQN computes more per step, yet on a laptop both take almost the same time**
(T3).

| | Double DQN | PPO |
|---|---|---|
| Steps to 90 % of the final return (greedy policy) | 40,000 | 10,000 |
| Steps to the return of `ttc_rule` (22.70) | 10,000 (5/5 seeds) | 10,000 (5/5 seeds) |
| Gradient steps per environment step | 4 | 0.16 |
| Training time for 200,000 steps | 73,486 s (20 h 25 min) | 70,515 s (19 h 35 min) |
| Environment steps per second | 2.72 | 2.84 |
| Time to choose one action | 0.25 ms | 0.32 ms |

- Learning curves are measured every 10,000 steps, so "10,000" means that the target was reached at the first measurement.
- PPO needs 96 % of the training time of Double DQN, although Double DQN makes about 26 times more gradient steps. *Inference:* most of the
  time goes to the simulation (0.35–0.37 s per step), not to the networks.
- Times come from one run per algorithm, alone on an Intel Core i7-6820HQ (4 cores, CPU only), and exclude the evaluations made during
  training. Read the ratio, not the absolute seconds. Short background tasks ran during both runs, for less than 10 minutes out of about
  20 hours each.
- Batched training on two Kaggle T4 GPUs reached about 210 steps per second in total, against about 10.6 on the laptop with 6 parallel processes.

### 6.9 Qualitative behaviour (comparison 8)

**The algorithms learned two driving styles. Double DQN drives fast, weaves between lanes and takes risks. PPO drives slowly, keeps its lane and
follows the car in front.**

![Action distribution](../figures/full/F8.png)

*Figure F8. Share of each proposed action at medium density, without the shield.*

| Medium density, no shield, range over the four rewards | Double DQN | PPO | Source |
|---|---|---|---|
| Lane changes per episode | 7.4–12.3 | 0.7–2.7 | T1 |
| Lane changes reversed within 3 steps, per episode | 1.8–4.7 | 0.0–0.1 | T1 |
| Share of `FASTER` | 27–43 % | 7–12 % | S20 |
| Most frequent crash type | During a lane change (141 of 194, 73 %) | Rear-end into the car in front (83 of 109, 76 %) | T4 |

**Videos.** We recorded 48 episodes, all from runs with seed 0, chosen from a list written beforehand. Each replay matches the evaluated episode
(number of steps, crash or not, last three actions). They illustrate behaviour; they do not replace the rates above.

- **Double DQN, 20 crashes at medium density.** 18 happen during a lane change: in 8, the ego moves into a car driving beside it or slightly
  behind; in 6, it moves into a lane with a car close ahead; in 4, all with reward B, it leaves its lane too late and clips the car in front. The
  other 2 are rear-end crashes.
- **PPO, 11 crashes.** 10 are rear-end crashes into a slower car, with the gap closing over several seconds. The ego is always in an outer lane, and
  its last action is `SLOWER` or a lane change towards the road edge, which has no effect there. In the last one, another car cuts in while the ego
  is also changing lane.
- **Same episode with and without the shield, high density.** Double DQN crashes at step 22 without the shield and completes the 40 steps with it.
  PPO crashes at step 31 in both cases: it was already braking, and the shield can only choose `SLOWER` too.
- **PPO at low density, 3 crashes.** All are rear-end crashes in the right lane while the lanes to the left are almost empty: PPO does not overtake.
- **Agents trained with the shield, shield off, 4 episodes.** All crash during a lane change, at steps 6 and 11 (Double DQN) and 6 and 31 (PPO).
- **Successful episodes, 4 videos.** Double DQN with B completes its episodes with 7 lane changes at 30.0 m/s without the shield, and 4 lane changes
  at 28.0 m/s with it (two different episodes). PPO changes lane only once per episode.

**Crash labels.** Of 9,695 crash episodes, 41 have a video. An AI assistant (Claude) reviewed their frames and filled in the crash type; it agreed with the
label suggested by the program in all 41 cases (24 lane-change conflicts, 17 rear-end crashes; S22). All other crash types in this report are the
program's suggestions.

## 7. Discussion (comparison 10)

### 7.1 Answers to the research questions

In this setting, the shield gives better and more uniform safety than changing the reward. It brings eight very different policies to the same
collision range. The reward does not do that for Double DQN, and for PPO it helps only up to a point. In return, the shield takes most of Double DQN's
speed advantage.

Two points limit this answer. First, the safety behind the shield is mostly the work of the shield: a random policy behind it is about as safe as the
learned ones (Section 7.3). Second, the comparison is not balanced: the shield was revised during calibration and sees more than the policy, while the
rewards were kept as first written (Section 8).

| Question | Answer | Hypotheses |
|---|---|---|
| RQ1 | PPO: yes. Reward A crashes in 26 % of episodes, the other three in 3–6 %; a heavier penalty helps up to weight 2. Double DQN: hardly (17–22 %; a heavier penalty only slows the car). A higher return is not safer when the two algorithms are compared | H1a rejected, H1b supported |
| RQ2 | No. Dense traffic is more dangerous for every configuration, but only 5 of 8 pairs rise above the floor. PPO is most dangerous in light traffic. Mixed-density training helps Double DQN only | H2 rejected |
| RQ3 | The shield lowers collisions in every cell, beyond noise in 15 of 16. At high density it costs Double DQN 4–7 m/s and PPO less than 1 m/s. A random policy with the shield is about as safe as the learned ones. The shield is best added at deployment to a policy trained without it | H3a, H3b rejected |
| RQ4 | Two driving styles. PPO reaches its final return in fewer steps; Double DQN reaches a higher return. PPO reacts to the reward. There are signs that PPO depends on γ and Double DQN on the learning rate. Training time on a laptop is almost the same | Q4, descriptive |

The hypotheses had to hold for every pair, so one failing pair is enough to reject. H1a fails because of Double DQN, H2 because of three of eight pairs, H3a
because of one cell, and H3b because the four PPO pairs move the other way. For H2 and H3a, most component comparisons go in the predicted direction.

### 7.2 Why the reward is not enough

The assignment states that a large collision penalty does not guarantee collision avoidance. Our data confirm this for Double DQN, and for PPO beyond weight 2.
Three reasons follow from the structure of the reward; they are *inferences* and were not tested separately.

1. **A crash is already very expensive,** because it ends the episode. With γ = 0.9 and at most 1 point per step, the lost future reward is worth up to about
   10 points, while the direct penalty after normalisation is about 1 point. A larger weight hardly changes the total loss.
2. **Under `affine01`, a heavier penalty mostly weakens the incentive to drive fast** (Section 6.4).
3. **A heavier penalty adds no information** about what leads to a crash. Double DQN crashes mostly during lane changes, and the policy does not see cars more
   than 10 m behind. This explains only part of the problem: of 141 lane-change crashes at medium density, 35 (25 %) involve a car behind (S14).

The literature is divided. Several papers find that safety penalties or bonuses work (Chen et al. 2023; Baheri et al. 2020; Yavas et al. 2023; Lv et al. 2022), but
each differs from our setting in at least one respect, such as an active safety supervisor or extra predictive information. Kamran et al. (2022), who only raise
the weight as we do, reach 0 % collisions with PPO at a much larger weight, with much slower driving. Our conclusion is therefore conditional: `affine01`
normalisation, crashes that end the episode, 200,000 steps, 5 seeds, and the range of weights we tested.

### 7.3 The price and the limits of the shield

- **Most of the safety comes from the shield itself.** A random policy behind it crashes in only 6 % of episodes at medium density, and no learned policy
  with the shield differs from it beyond noise (R1).
- **What does training bring, then?** *Without* the shield, a great deal: at medium density a random policy crashes in 94 % of episodes, the learned ones in
  4.8–27.2 %. *With* the shield, little that we can measure: Double DQN is about 1 m/s faster than the random policy at medium density and covers 46–62 m more in
  40 s (S23). A test with more evaluation episodes would be needed to tell whether the learned policies are also safer. The hand-written
  `ttc_rule` crashes in 10 % of episodes at 22.4 m/s, more than both on the estimates; a plausible reason is that it cannot change lanes.
- **The price depends on the driving style.** The shield is cheapest when the policy is already cautious.
- **The shield is a set of heuristics, without a formal guarantee.** It almost removes lane-change crashes but not rear-end crashes, and 14.0–20.8 % of
  episodes at high density still end in a crash.
- **A policy trained with a shield must be deployed with the same shield,** even if interventions were penalised.

### 7.4 Strengths and weaknesses of each approach

| | Double DQN (value-based) | PPO (policy-based) |
|---|---|---|
| Strengths | Reuses data through the replay buffer. Highest return and speed; changes lanes to overtake | Reaches 90 % of its final return after 10,000 steps. Little computation per step. Cautious, few near-collisions. Reacts to the reward in the direction the designer wants: A is more dangerous, heavier penalties are safer up to a point |
| Weaknesses | Crashes more than PPO with 3 of 4 rewards (significantly with 2), mostly during lane changes. Hard to steer through the reward. Large variation across seeds with B. Loses the most speed under the shield. Signs of sensitivity to the learning rate | Slow. Generalises badly to light traffic (31–71 % collisions). Signs of sensitivity to γ. Changes its driving style completely when trained with the shield |

These are properties of the two algorithms *in this setting*, not of the two families. In Park et al. (2025), for example, PPO changes lanes almost four times as
often as DQN at density 1.0, and at density 2.0 DQN crashes less than PPO.

### 7.5 PPO in light traffic: an open question

PPO's high collision rate at low density is not explained. Our first hypothesis was distribution shift: the policy meets states it rarely saw in training,
accelerates, and does not brake in time. E3b does not support it, because PPO trained on mixed density has seen light traffic and still crashes in 28.7 % of
episodes there. Another possibility, not tested, is that PPO never learns to brake in time from high speed at any density.

### 7.6 What changed during the design

1. **TTC-only shield (D2).** *Seen:* a random policy behind the shield still crashed in 84 % of episodes. *Cause:* the TTC is infinite when the gap is not
   closing. *Change:* headway rules. *Result:* 0 % at medium density on the calibration seeds.
2. **High density (D1).** *Seen:* at density 1.5, a car that only slows down crashes in 42 % of episodes, so policies could hardly be told apart. *Change:* density
   1.25, where the figure was 16 % during calibration.
3. **Double DQN updates (D4, D5).** *Seen:* the return jumped by 11–18 % between two measurements. *Change:* 4 updates per step, chosen among three candidates
   by a rule written in advance (+32.6 %).
4. **Training length (D6).** *Seen:* no point before 200,000 steps met the stability rule; for example, Double DQN with C crashed in 48 % of episodes at 150,000
   steps and 26 % at 200,000. *Change:* 200,000 steps, and a GPU rewrite of the simulator to make this affordable.

### 7.7 Position in the literature

This comparison is based on the 79 papers collected for the project. It is not a systematic review.

- **Already known.** An explicit safety mechanism can matter more than the reward (Lv et al. 2022; Chen et al. 2023). A high return can go with dangerous
  driving (Knox et al. 2023; Stooke et al. 2020). Collisions rise with density. Training with a safety layer creates dependence, also on highways (Krasowski,
  Wang and Althoff 2020; Mirchevska et al. 2018, the latter without a control group).
- **Disputed.** The effect of the collision penalty, and the driving styles of the two families.
- **Appears new, within these 79 papers.**
  - PPO is most dangerous at a density *below* its training density, and mixed-density training does not fix it.
  - The price of the shield moves in opposite directions with density for the two algorithms.
  - An intervention penalty reduces dependence for Double DQN but not for PPO. In Krasowski et al. (2023), a penalty strongly lowers PPO's intervention
    rate, measured with the safety layer still on.

## 8. Limitations

**Statistics**

- There are 5 seeds per configuration, and 3 in E5 and E6. Bootstrap intervals from few runs are too narrow: we estimate that a "95 %" interval from 5 runs
  covers about 85 %. Agarwal et al. (2021) and Colas et al. (2018) report similar problems.
- The intervals only reflect variation between runs. All runs are tested on the same 50 episodes, and the choice of episodes matters: Double DQN with the default
  reward crashes in 44.8 % of episodes at high density on the `final` seeds and 59.2 % on the `select` seeds (S16). When this is included (R1, added after
  seeing the results), the shield lowers collisions beyond noise in 8 of 16 cells instead of 15 (`final`), and in 6 instead of 13 (`select`). No cell shows a
  learned policy with the shield to be different from a random policy with the same shield.
- "No difference" means "no difference detected". There is no correction for multiple comparisons.
- Baselines and the floor are measured on 50 episodes. The 10-point rise of the floor used in H2 rests on 1 and 6 crashes.
- The rules of H1b, H2 and H3a were revised on 10–13 December, after calibration data but before the main results.

**Design**

- The comparison favours the shield in two ways.
  - *Tuning.* The first version of the shield worked badly and was revised during calibration, with a random policy as the test: the collision rate of that
    policy at medium density fell from 84 % to 0 % (D2). The weights of rewards A, B and C were never adjusted in the same way (D14); only the collision weight of C was varied,
    in E2. Better-tuned rewards could narrow the gap.
  - *Information.* The shield sees cars behind the ego; the policy does not.
- E2 mixes two effects. Because every reward is rescaled to [0, 1], a heavier collision penalty also shrinks the speed and TTC terms. "A heavier penalty does
  not make Double DQN safer" therefore holds for this normalisation, not for collision penalties in general. Rewards without it were only tried in
  calibration, with one seed per case (D14).
- The ego cannot drive below 20 m/s, so some crashes at high density cannot be avoided by braking.
- TTC is sampled once per second and is a poor indicator for lateral conflicts. The near-collision metric only considers the car in front, so it probably
  underestimates the risk of Double DQN. The thresholds of the shield were not varied.
- Hyper-parameters were chosen on one seed. The two algorithms have the same number of environment steps, not the same amount of computation.
- We did not show that behaviour has fully stabilised at 200,000 steps.

**Origin of the data**

- Training used a GPU rewrite of the simulator on Linux; evaluation used the original highway-env on Windows.
- To save time, medium density uses 45 vehicles instead of 50. In a late check with fast agents, 1 of 20 episodes changed its outcome (D20). All configurations use
  the same 45-vehicle environment, so comparisons are not affected, but absolute numbers may differ slightly from highway-env with 50 vehicles.
- Crash types are program suggestions, checked on 41 videos of seed-0 runs (0.4 % of all crashes).

**Scope**

- One straight-road scenario, other drivers with one level of aggressiveness, perfect sensors. E4b uses one reward and one penalty value; E6 uses Double DQN only.
  Nothing here can be transferred to real cars.

## 9. Possible extensions

1. Add constrained reinforcement learning (PPO-Lagrangian or CPO) with an equivalent for Double DQN, and compare it with the shield under the same budget.
2. Give the shield a collision-free longitudinal controller, such as IDM used as adaptive cruise control (Hoel et al. 2020), or a formally verified safety layer
   (Wang and Althoff 2024). Both require removing the 20 m/s floor.
3. Reduce dependence on the shield: vary the intervention penalty, or fade the shield out during training (Carr et al. 2023).
4. Find out why PPO crashes in light traffic: measure braking from high speed, train and test on every pair of densities.
5. Vary the thresholds of the shield; compute TTC for all surrounding cars and more often than once per second.
6. Penalise a low TTC with the car *behind* in the target lane (Yavas et al. 2023), aimed at Double DQN's lane-change crashes.
7. Use at least 20 seeds for the main comparisons (Colas et al. 2018), and repeat E5 with more seeds.
8. Test other highway-env scenarios, noisy observations and different mixes of aggressive drivers (Wu et al. 2023).

## 10. Reproducibility

- **Code.** <https://github.com/nhantpv/SIA_RL_Project>. `README.md` explains installation, tests, the full experiment matrix, figures and videos. The training and
  evaluation code and the configuration are frozen at tag `v1.0-frozen` (commit `9dafcd0`); tags `v1.1-frozen` to `v1.4-frozen` only change the analysis and the figures.
- **Training.** The 149 runs were trained with <https://github.com/nhantpv/highway_gpu>, commit `231b76f` (recorded in the results as `aca6942`; the commit messages were edited later, the files were not).
- **Seeds and versions.** Training seeds 0–4; evaluation seeds from 1,000,000. Each run stores its configuration, commit and library versions. Evaluation used Python
  3.13.5, PyTorch 2.15.0 (CPU), NumPy 2.5.5, gymnasium 1.4.0 and highway-env 1.12.2.
- **Figures and tables.** Three commands rebuild them from `results/full`, without the trained models: `python -m scripts.make_figures --scale full --require-all`,
  `python -m scripts.robustness --scale full` (and again with `--seed-set select`) and `python report/supplementary.py`.
- **Checks made.** All 278 tests pass. Tables and PNG figures rebuild byte for byte. The main tables and the five verdicts were recomputed by a separate program that does
  not use the project's analysis code. The installation was tested in a fresh clone, on the same machine.
- **Trained models** (`model.pt`) are not in git. They are only needed to replay episodes, record videos or evaluate again.

## References

- Abouelazm, Michel and Zöllner (2024). *A Review of Reward Functions for Reinforcement Learning in the Context of Autonomous Driving*. arXiv 2405.01440.
- Agarwal et al. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. NeurIPS 34. arXiv 2108.13264.
- Alshiekh et al. (2018). *Safe Reinforcement Learning via Shielding*. AAAI. arXiv 1708.08611.
- Baheri et al. (2020). *Deep Reinforcement Learning with Enhanced Safety for Autonomous Highway Driving*. arXiv 1910.12905.
- Booth, Knox, Shah, Niekum, Stone and Allievi (2023). *The Perils of Trial-and-Error Reward Design: Misdesign through Overfitting and Invalid Task Specifications*. AAAI 37, 5920–5929.
- Carr, Junges, Jansen and Topcu (2023). *Safe Reinforcement Learning via Shielding under Partial Observability*. AAAI. arXiv 2204.00755.
- Chen, Hajidavalloo, Li, Chen, Wang, Jiang and Wang (2023). *Deep Multi-Agent Reinforcement Learning for Highway On-Ramp Merging in Mixed Traffic*. IEEE Transactions on Intelligent Transportation Systems 24(11), 11623–11638. DOI 10.1109/TITS.2023.3285442.
- Colas, Sigaud and Oudeyer (2018). *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments*. arXiv 1806.08295.
- Gao, Wang, Fan, Gao and Zhao (2024). *Constraints Driven Safe Reinforcement Learning for Autonomous Driving Decision-Making*. IEEE Access 12, 128007–128023.
- Henderson, Islam, Bachman, Pineau, Precup and Meger (2018). *Deep Reinforcement Learning That Matters*. AAAI. arXiv 1709.06560.
- Hoel, Driggs-Campbell, Wolff, Laine and Kochenderfer (2020). *Combining Planning and Deep Reinforcement Learning in Tactical Decision Making for Autonomous Driving*. IEEE Transactions on Intelligent Vehicles 5(2), 294–305. DOI 10.1109/TIV.2019.2955905.
- Hoel, Wolff and Laine (2018). *Automated Speed and Lane Change Decision Making using Deep Reinforcement Learning*. IEEE ITSC, 2148–2155. arXiv 1803.10056.
- Kamran, Simão, Yang, Ponnambalam, Fischer, Spaan and Lauer (2022). *A Modern Perspective on Safe Automated Driving for Different Traffic Dynamics using Constrained Reinforcement Learning*. IEEE ITSC, 4017–4023. DOI 10.1109/ITSC55140.2022.9921907.
- Kiran et al. (2022). *Deep Reinforcement Learning for Autonomous Driving: A Survey*. IEEE Transactions on Intelligent Transportation Systems 23(6), 4909–4926. DOI 10.1109/TITS.2021.3054625.
- Knox, Allievi, Banzhaf, Schmitt and Stone (2023). *Reward (Mis)design for Autonomous Driving*. Artificial Intelligence 316, 103829. arXiv 2104.13906.
- Krasowski, Wang and Althoff (2020). *Safe Reinforcement Learning for Autonomous Lane Changing Using Set-Based Prediction*. IEEE ITSC.
- Krasowski et al. (2023). *Provably Safe Reinforcement Learning: Conceptual Analysis, Survey, and Benchmarking*. arXiv 2205.06750.
- Lamei and Haeri (2025). *Lane Change Decision Making Using Deep Reinforcement Learning*. ICEE, 357–362. DOI 10.1109/ICEE67339.2025.11213683.
- Leurent (2018). *An Environment for Autonomous Driving Decision-Making* (highway-env). Software, <https://github.com/Farama-Foundation/HighwayEnv>.
- Li, Wu, Yang et al. (2026). *Deep reinforcement learning for autonomous driving decision-making: Algorithms, applications and challenges*. Engineering Applications of Artificial Intelligence 184, 116390. DOI 10.1016/j.engappai.2026.116390.
- Lu, He, van Lint, Tu, Happee and Wang (2021). *Performance evaluation of surrogate measures of safety with naturalistic driving data*. Accident Analysis and Prevention 162, 106403. DOI 10.1016/j.aap.2021.106403.
- Lv, Pei, Chen and Xu (2022). *A Safe and Efficient Lane Change Decision-Making Strategy of Autonomous Driving Based on Deep Reinforcement Learning*. Mathematics 10, 1551.
- Mahmud, Ferreira, Hoque and Tavassoli (2017). *Application of proximal surrogate indicators for safety evaluation: A review of recent developments and research needs*. IATSS Research 41, 153–163. DOI 10.1016/j.iatssr.2017.02.001.
- Mirchevska, Pek, Werling, Althoff and Boedecker (2018). *High-level Decision Making for Safe and Reasonable Autonomous Lane Changing using Reinforcement Learning*. IEEE ITSC, 2156–2162.
- Park, Ajani and Mallipeddi (2025). *Impact of Traffic Density on Reinforcement Learning-Based Autonomous Driving*. ICTC, 1219–1224. DOI 10.1109/ICTC66702.2025.11388183.
- Schulman et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR. arXiv 1506.02438.
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv 1707.06347.
- Stooke, Achiam and Abbeel (2020). *Responsive Safety in Reinforcement Learning by PID Lagrangian Methods*. ICML.
- van Hasselt, Guez and Silver (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI.
- Vogel (2003). *A comparison of headway and time to collision as safety indicators*. Accident Analysis and Prevention 35, 427–433.
- Wang and Althoff (2024). *Safe Reinforcement Learning for Automated Vehicles via Online Reachability Analysis*. IEEE Transactions on Intelligent Vehicles 9(9), 5490–5505. DOI 10.1109/TIV.2023.3344226.
- Wu, Chandra, Guan, Bedi and Manocha (2023). *iPLAN: Intent-Aware Planning in Heterogeneous Traffic via Distributed Multi-Agent RL*. arXiv 2306.06236.
- Yavas, Kumbasar and Ure (2023). *A Real-World Reinforcement Learning Framework for Safe and Human-Like Tactical Decision-Making*. IEEE Transactions on Intelligent Transportation Systems 24(11), 11773–11784. DOI 10.1109/TITS.2023.3292981.
- Ye, Cheng, Wang, Chan and Zhang (2020). *Automated Lane Change Strategy using Proximal Policy Optimization-based Deep Reinforcement Learning*. arXiv 2002.02667.

## Appendix A. Hyper-parameters (T6)

| Double DQN | Value | PPO | Value |
|---|---|---|---|
| Network | 2 × 256, ReLU | Networks | actor and critic, 2 × 256 each, Tanh |
| Learning rate | 5·10⁻⁴ | Learning rate | 3·10⁻⁴ |
| Discount γ | 0.9 | Discount γ | 0.9 |
| ε | 1.0 → 0.05 over 30,000 steps | GAE λ | 0.95 |
| Replay buffer | 50,000 | Rollout length | 512 |
| Batch size | 64 | Epochs / minibatch | 10 / 64 |
| Learning starts | 1,000 steps | Clip range | 0.2 |
| Target update | every 500 steps | Entropy / value coefficients | 0.01 / 0.5 |
| Updates per environment step | 4 | Gradient norm clip | 0.5 |
| Gradient norm clip | 10 | Total steps | 200,000 |
| Total steps | 200,000 | | |

## Appendix B. Verdicts of the pre-registered rules (H_verdicts)

| Hypothesis | Verdict | Detail |
|---|---|---|
| H1a | Rejected | Holds for PPO, not for Double DQN (collisions do not fall with the weight) |
| H1b | Supported | 12 of 28 pairs when scored with default, A or C; 0 of 28 with B; 0 of 48 within one algorithm |
| H2 | Rejected | 5 of 8 pairs rise more than the floor; failing: Double DQN B, PPO A, PPO C. All 8 rise above 0 |
| H3a | Rejected | Part (i): 15 of 16 cells; part (ii): 3 supported, 1 inconclusive, 0 rejected |
| H3b | Rejected | 4 of 8 pairs rise with density (Double DQN); the 4 PPO pairs fall |
