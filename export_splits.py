"""
Export the inferred VM / segment identifiers and the exact split boundaries used in the paper.

Usage (the main script must be saved next to this file as benchmark.py, and Bitbrains.csv must be available):
    python export_splits.py

Importing benchmark.py loads the CSV and builds the features (no model is trained).
Outputs (in ./splits/):
    segments_and_splits.csv  one row per segment (218 used / 250 inferred)
    vm_partition.csv         by-VM protocol: partition of every inferred VM
Row indices refer to the CLEANED table (rows with CPU capacity = 0 removed, original order kept),
and to 0-based row positions inside each segment after feature construction.
The printed totals can be compared with Table 2 of the paper.
"""
import os
import numpy as np
import pandas as pd
import benchmark as ab

L = ab.LOOKBACK
min_rows = max(10 * L, 200)

# --- by-VM partition: identical logic to benchmark.prepare_data -------------------------------
vm_ids = sorted({int(g["_vm"].iloc[0]) for g in ab.eng})
perm = np.random.RandomState(ab.SPLIT_SEED).permutation(vm_ids)
n_tr, n_va = int(len(perm) * 0.72), max(1, int(len(perm) * 0.08))
vm_part = {int(v): ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
           for i, v in enumerate(perm)}

rows = []
for g in ab.eng:
    n = len(g)
    used = n >= min_rows
    vm = int(g["_vm"].iloc[0])
    a, b = int(n * 0.72), int(n * 0.80)               # within-VM boundaries (exclusive end rows)
    r = dict(segment_id=int(g["_seg"].iloc[0]), vm_id=vm, rows_after_features=n, used=used,
             first_cleaned_row=int(g.index[0]), last_cleaned_row=int(g.index[-1]),
             first_timestamp=(g["_t"].iloc[0] if "_t" in g else ""),
             last_timestamp=(g["_t"].iloc[-1] if "_t" in g else ""),
             by_vm_partition=vm_part[vm] if used else "")
    if used:
        r.update(within_train_end_row=a, within_val_end_row=b,
                 within_train_windows=max(0, a - L),
                 within_val_windows=b - max(a, L),
                 within_test_windows=n - max(b, L),
                 by_vm_windows=n - L)
    rows.append(r)

seg = pd.DataFrame(rows)
os.makedirs("splits", exist_ok=True)
seg.to_csv("splits/segments_and_splits.csv", index=False)
pd.DataFrame(sorted(vm_part.items()), columns=["vm_id", "by_vm_partition"]).to_csv("splits/vm_partition.csv", index=False)

u = seg[seg.used]
print(f"segments after feature construction: {len(seg)} | used: {len(u)} | rows used: {int(u.rows_after_features.sum()):,}")
print("within-VM windows train/val/test:",
      f"{int(u.within_train_windows.sum()):,} / {int(u.within_val_windows.sum()):,} / {int(u.within_test_windows.sum()):,}")
print("by-VM VMs train/val/test:", {k: sum(v == k for v in vm_part.values()) for k in ("train", "val", "test")})
print("by-VM windows train/val/test:",
      {k: int(u[u.by_vm_partition == k].by_vm_windows.sum()) for k in ("train", "val", "test")})
print("-> compare with Table 2 of the paper; files written to ./splits/")
