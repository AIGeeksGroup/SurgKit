# Reproducing SCOUT

## Data and coordinate system

The dataset contains **27,523 nodes across 12 simulated anatomies**. Each NPZ is a directed graph for one anatomy and acoustic realization. A pose maps probe coordinates to the common patient frame in millimeters. Its columns give lateral, elevation and depth axes. The L4 reference is the mean of unique mesh vertices. This geometric proxy supports research on coarse localization.

| Field | Shape | Use |
| --- | --- | --- |
| poses | V × 4 × 4 | Tracked or candidate poses |
| neighbors | V × 14 | Directed commands in priority order, −1 for unavailable actions |
| features | V × 384 | Frozen image descriptors for the localizer |
| quality | V | Image intensity standard deviation for the contrast control |
| target | 3 | Reference coordinates for offline supervision and evaluation |

Remove previously visited nodes and duplicate destinations while preserving command order. Count the initial observation toward the six-view budget. If there is no valid action, use the last estimate for the endpoint and record only actual acquisitions in the rollout.

## Fixed localizer and supervision

For each descriptor, retrieve the five nearest reference descriptors by cosine similarity. Average their target offsets in probe coordinates, transform the result by the measured query pose, and average the resulting point predictions over the observed history.

For a history with current error e, independently append each candidate and compute its error e′. The signed gain is e − e′. Positive gain means this view reduced error for the fixed localizer. Center targets within each history. Center predictions in the same groups during training and give every history equal weight in the smooth L1 loss. A score of zero has no absolute success interpretation.

The scorer uses the current pose (12 values), up to five relative poses with validity flags (65), candidate geometry (15) and overlap with the latest and average observed slice (2). The overlap test uses tile centers inside a finite 10 mm slab. Image descriptors and reference targets never enter the scorer. The current-only ablation masks both history and overlap.

## Internal cross-fitting

Use the four disjoint groups in `protocol.json`. Hold out one group of three anatomies per fold. The other nine define the training set, evaluation retrieval bank and atlas. Exclude the query anatomy from the bank when preparing training labels. For each objective use seeds 17 and 23, 32 shared starts per anatomy and the last training epoch. The 768 endpoints per policy have equal weight because each anatomy has the same number of starts and seeds. The folds share training data. All 12 anatomies were used during development.

| Command objective | Selection rule |
| --- | --- |
| gain | Highest predicted relative localization gain |
| quality | Highest predicted relative intensity contrast |
| current_only | Highest predicted relative gain after masking history and overlap |

The gain run also evaluates the first valid command, random selection, minimum overlap, and proximity to the estimated or atlas target plane. The greedy one-step oracle sees the reference and candidate outcomes. It is an offline diagnostic. The `atlas_mm` field measures direct error of the constant atlas estimate, distinct from the endpoint of target-plane atlas guidance.

Compare the CSVs by protocol. The five-anatomy matched-supervision results in `matched.csv` use a separate training run. The four-fold results in `crossfit.csv` include auxiliary measures. The evaluation CLI recomputes endpoint distances from the graph and writes per-step estimates.

## Online simulation

The separate online network minimizes a cost. Its input retains the original 880 channels with only the first 94 active. The four-fold networks maximize a score. Use `scout.policy.rank` to apply the appropriate direction, and pass `current_only=True` for a current-only checkpoint.

`scout replay` verifies the scores and selected nodes for 60 recorded SCOUT decisions. `examples/online_metrics.py` reads measured outcomes from `online.csv`. These are replays of existing experiments on three anatomies. They do not reproduce robot physics or train the online checkpoint.

| Endpoint aggregation | SCOUT | Random | Atlas |
| --- | ---: | ---: | ---: |
| All 12 shared starts | 37.07 mm | 46.30 mm | 41.77 mm |
| 11 complete triplets | 38.18 mm | 45.34 mm | 42.03 mm |

At s0012, start 1015, Random exhausted its available motions at observation four. The all-start analysis carries the last estimate through budgets five and six. No endpoint is treated as a clinical success threshold.
