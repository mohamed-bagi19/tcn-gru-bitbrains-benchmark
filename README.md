# One-step-ahead CPU workload forecasting on Bitbrains: TCN-GRU benchmark

Code accompanying the paper *"Maximizing Green IoT Sustainability: A Hybrid TCN-GRU Model for Energy-Aware
Dynamic Workload Management in Edge-Cloud Architectures"*. It reproduces the forecasting benchmark, the
statistical tests, and the trace-driven provisioning simulation. The IoT–edge–cloud orchestrator described
in the paper is conceptual and is **not** implemented here.

## Contents
| File | Purpose |
|---|---|
| `benchmark.py` | Data loading, VM/segment inference, feature engineering, scaling, windows, all models, baselines, metrics, Diebold–Mariano and paired tests, provisioning simulation, sensitivity analyses, Excel/figure output |
| `export_splits.py` | Writes the inferred VM/segment identifiers and exact split boundaries to `splits/` |
| `splits/` | Output of `export_splits.py` (segment table and by-VM partition) |
| `requirements.txt` | Python dependencies (paper: TensorFlow 2.18, CPU-only, Windows 11) |

## Data
Not redistributed. Download the single-file Bitbrains extract from Kaggle
(<https://www.kaggle.com/datasets/gauravdhamane/gwa-bitbrains>), save it as `Bitbrains.csv` next to the scripts
(or set `CSV_PATH`). The file has no VM identifier column; VM boundaries are inferred from timestamps
(a new trace starts when time does not increase; a new segment also starts after a gap > 15 min).

## Run
```bash
pip install -r requirements.txt
python export_splits.py                       # optional: identifiers and split indices
SPLIT_MODE=within_vm python benchmark.py      # primary protocol (chronological 72/8/20 inside each segment)
SPLIT_MODE=by_vm     python benchmark.py      # secondary protocol (72/8/20 of whole VMs, seeded shuffle)
```
(On Windows PowerShell: `$env:SPLIT_MODE="within_vm"; python benchmark.py`.)
Results go to `results_v4_<SPLIT_MODE>/` (per-seed CSVs, `ablation_results.xlsx`, figures, `env_info.txt`).
Runs are checkpointed after every model/seed and resumed automatically.

## Settings used in the paper
Lookback T = 30; Adam (1e-3); Huber loss (delta = 1); batch 256; at most 40 epochs, each epoch on a fresh random 10 %
of the training windows; early stopping (patience 10) and ReduceLROnPlateau (patience 5, factor 0.5); seeds 42, 1, 2, 3, 4;
lookback sensitivity T in {10, 20, 60} (plus T = 30) with seeds 42, 1, 2, within-VM only.
Scalers are fitted on training rows only. TensorFlow op determinism is off, so results can differ slightly across
hardware and library versions.

## Naming of the simple baselines
Script labels use the index of the *target* row. The paper names them by the last observed value:
| Script label | Paper name |
|---|---|
| `Persistence y[t-1]` (last observed value) | Persistence y[t] (the "Reactive" policy in the simulation) |
| `Persistence y[t-2]` | Persistence y[t-1] |

## Notes
- `Size_MB` is an estimate (parameters x 4 bytes), not a measured weight-file size.
- Latency is measured on the machine running the script (CPU-only in the paper); it is not edge hardware.
- Energy values are model-based (analytical power model and simulation); they are not measurements.

## Citation
See `CITATION.cff`. Please cite the paper when using this code.
