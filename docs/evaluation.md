# Evaluation

## One environment, one policy

```bash
surgkit run surrol/NeedlePick-v0 --policy oracle --episodes 20
surgkit run surrol/NeedlePick-v0 --policy random --episodes 20 --record runs/demo --record-episodes 2
```

```python
report = surgkit.evaluate(env, policy, episodes=20, base_seed=0)
report.summary()          # success rate with interval, return, length, metrics, timing
report.to_jsonl("runs/needle_pick.jsonl")
```

Episode *i* uses seed `base_seed + i`. Two policies evaluated with the same
`base_seed` face the same episodes.

## A grid: environments × policies × perturbations

Describe the grid in TOML and run it:

```toml
[benchmark]
name = "surrol-robustness"
output = "runs/surrol-robustness"
episodes = 50
base_seed = 0

[[env]]
id = "surrol/NeedlePick-v0"
kwargs = { images = false }          # arguments for the simulator adapter

[[policy]]
name = "oracle"                      # the label in tables
framework = "oracle"                 # any policy known to surgkit.load
# kwargs = { ... }                   # arguments for the framework adapter
# n_action_steps = 8                 # how much of each action chunk to execute

[[perturbation]]
name = "clean"

[[perturbation]]
name = "action-noise-0.1"
wrappers = [ { type = "action_noise", sigma = 0.1 } ]
```

```bash
surgkit bench configs/benchmarks/surrol_robustness.toml
surgkit summary runs/surrol-robustness                       # the table
surgkit summary runs/surrol-robustness --compare oracle random   # paired tests
```

Properties you can rely on:

- **Append-only, resumable.** One JSON line per episode in `results.jsonl`.
  Rerunning skips what is there; raising `episodes` extends the run.
- **Shardable.** `--shard 0/4 … --shard 3/4` on four machines sharing the
  output directory.
- **Failures do not stop the run.** A policy that cannot be loaded is logged
  and its cell skipped; an episode that crashes is recorded with its error.
  Errors are excluded from success rates and counted in their own column.
- **Unknown is not failure.** Episodes from a simulator that defines no success
  have `success = null` and are left out of success rates.

Wrapper types: `time_limit`, `image_noise`, `image_brightness`,
`image_occlusion`, `state_noise`, `action_noise`, `action_delay`,
`instruction`. See `surgkit/wrappers.py` for their arguments.

## Statistics

| Quantity | Method | Function |
|---|---|---|
| Success rate | Wilson score interval | `stats.wilson_interval` |
| Return, length, any metric | Percentile bootstrap of the mean | `stats.bootstrap_ci`, `stats.summarize` |
| Two policies, same episodes, success | Exact McNemar test | `stats.mcnemar_exact` |
| Two policies, same episodes, a metric | Paired bootstrap of the difference | `stats.paired_bootstrap` |
| Many comparisons | Holm step-down adjustment | `stats.holm` |

Why these. Success counts are small-sample binomials, where the usual
"mean ± std" interval is wrong near 0 % and 100 % (it gives ±0 for 20/20); the
Wilson interval is not. Policies evaluated on the same seeds are paired
samples, and a paired test is far more sensitive than comparing two
intervals. A grid produces many comparisons, so p-values are adjusted.

How many episodes? The half-width of a 95 % interval at a success rate near
50 % is about ±14 points at n = 50, ±10 at n = 100, ±7 at n = 200. Decide what
difference you need to resolve before choosing n.

## Reference rows

Every table should include three policies that need no model:

- `oracle`: the simulator's scripted expert, where it ships one. An upper
  reference, and a check that the task is solvable as configured.
- `random`: uniform actions. Shows what the success criterion gives away.
- `zero`: no motion. Catches tasks that start in a success state.

## Measured on SurRoL

`configs/benchmarks/surrol_baselines.toml`, 50 episodes per cell, seeds 0–49,
SurRoL `main` @ `a903fa6`, NumPy 1.26.4, PyBullet 3.2.7:

Success rate in % with 95 % Wilson interval, n = 50 per cell, no errors in any cell.

| task | oracle | random | zero |
|---|---|---|---|
| `NeedleReach-v0` | 100% [93, 100] | 0% [0, 7] | 0% [0, 7] |
| `GauzeRetrieve-v0` | 100% [93, 100] | 0% [0, 7] | 0% [0, 7] |
| `NeedlePick-v0` | 100% [93, 100] | 0% [0, 7] | 0% [0, 7] |
| `PegTransfer-v0` | 100% [93, 100] | 0% [0, 7] | 0% [0, 7] |
| `NeedleRegrasp-v0` | 98% [90, 100] | 0% [0, 7] | 0% [0, 7] |
| `BiPegTransfer-v0` | 94% [84, 98] | 0% [0, 7] | 0% [0, 7] |
| `ECMReach-v0` | 98% [90, 100] | 0% [0, 7] | 0% [0, 7] |
| `MisOrient-v0` | 88% [76, 94] | 0% [0, 7] | 0% [0, 7] |
| `StaticTrack-v0` | 94% [84, 98] | 0% [0, 7] | 0% [0, 7] |
| `ActiveTrack-v0` | – (return 482) | – (return 45) | – (return 145) |

Reading the table: every task is solvable as configured (the expert is at
88–100 %), and random actions or standing still never succeeded in 50 episodes.
The scripted expert is not perfect on five tasks, so "oracle" is a reference,
not a ceiling of 100 %. `ActiveTrack-v0` defines no success upstream, so
SurgKit reports none; its rows show the mean return instead (episodes end
early when the target leaves the view).

`configs/benchmarks/surrol_robustness.toml`, the scripted expert under
perturbation, 50 episodes per cell:

Success rate in % with 95 % Wilson interval, n = 50 per cell. `action-noise-σ`
adds Gaussian noise of standard deviation σ to the normalised action;
`action-delay-k` applies each action k control steps late.

| task | clean | noise 0.02 | noise 0.05 | noise 0.1 | noise 0.3 | delay 1 | delay 2 |
|---|---|---|---|---|---|---|---|
| `NeedleReach-v0` | 100% [93, 100] | 100% [93, 100] | 100% [93, 100] | 100% [93, 100] | 46% [33, 60] | 94% [84, 98] | 6% [2, 16] |
| `GauzeRetrieve-v0` | 100% [93, 100] | 2% [0, 10] | 0% [0, 7] | 0% [0, 7] | 0% [0, 7] | 10% [4, 21] | 0% [0, 7] |
| `NeedlePick-v0` | 100% [93, 100] | 0% [0, 7] | 0% [0, 7] | 0% [0, 7] | 0% [0, 7] | 100% [93, 100] | 0% [0, 7] |
| `PegTransfer-v0` | 100% [93, 100] | 100% [93, 100] | 84% [71, 92] | 24% [14, 37] | 0% [0, 7] | 2% [0, 10] | 0% [0, 7] |

Reading the table: this measures the *scripted expert*, not the tasks. Its
waypoint logic advances only when the tool tip has settled on a waypoint
(position error below 10⁻⁴ × scale and yaw error below 10⁻² rad in
`needle_pick.py`). Noise that is harmless in a reaching task (`NeedleReach`
is unaffected up to σ = 0.1) keeps the tip from settling, and in `NeedlePick`
with σ = 0.02 the expert completes none of its four waypoints in four of five
episodes we inspected, against three or four without noise. It has no margin
for latency either: a delay of two steps brings every task to 6 % or less.
Two consequences for studies: an oracle is an upper reference only in the
unperturbed condition, and demonstrations collected from it contain no
recovery behaviour. Observation perturbations are not listed because the
expert reads simulator state, not observations.

The summary tables and resolved grids behind both tables are in
[`docs/results/`](results); `surgkit bench` with the two configs regenerates
the per-episode records.

## Reporting checklist

For any number produced with SurgKit that goes into a paper:

- [ ] simulator and framework commits, and the SurgKit version;
- [ ] the benchmark TOML (it fully specifies the grid) and `results.jsonl`;
- [ ] episodes per cell, the seed range, and that seeds are shared across policies;
- [ ] the success criterion, and where it comes from: upstream, or thresholds you chose;
- [ ] `n_action_steps` and any `action_transform` for chunked policies;
- [ ] intervals with their method; for comparisons, the paired test and the correction;
- [ ] the error count per cell;
- [ ] `oracle`, `random` and `zero` rows.
