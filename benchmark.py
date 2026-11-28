# ==========================================================
# One-step-ahead CPU workload forecasting on Bitbrains traces
# Benchmark of LSTM / GRU-only / CNN-GRU / TCN-only / TCN-GRU / attention variants,
# simple baselines, DM and paired tests, and a trace-driven provisioning simulation.
# Run:  SPLIT_MODE=within_vm python benchmark.py   (or by_vm)   -- see README.md
# ==========================================================
import os, gc, time, random, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")                      # save figures to files (works in terminal and notebooks)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, LSTM, GRU, Dense, Dropout,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D,
    Conv1D, Add, SpatialDropout1D, Cropping1D, Flatten)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge

# ----------------------------- CONFIG ----------------------
CSV_PATH   = "Bitbrains.csv"      # place the file next to this script, or set the full path
SPLIT_MODE = os.environ.get("SPLIT_MODE", "within_vm")   # "within_vm" or "by_vm"
                                  # "by_vm"    : whole VMs held out (72/8/20 of VMs, seeded shuffle)
SPLIT_SEED = 0
OUT_DIR    = f"results_v4_{SPLIT_MODE}"   # tip: append _noCPUt if you run INCLUDE_CPU_T=False
SEEDS      = [42, 1, 2, 3, 4]
LOOKBACK   = 30
EPOCHS     = 40                 # cap; EarlyStopping (patience 10) still active
BATCH      = 256
OVERLOAD_PCT = 99                 # "high load" = actual >= this percentile of TRAIN CPU (p90 ~ 1.3% CPU here = meaningless)
SAMPLE_HOURS = 5.0 / 60.0
P_IDLE, P_MAX, PUE = 80.0, 250.0, 1.5
QUICK_TEST    = False             # smoke test first: 1 seed, 3 epochs, every 10th window. Set False for the real run.
TRAIN_STRIDE  = 10                # real run: use every k-th TRAIN window (windows overlap ~97%; 3-5 loses little, 3-5x faster)
INCLUDE_CPU_T = True              # add the CURRENT CPU value (row t) as a feature -> true one-step-ahead
ABORT_IF_NO_RESUME = False       # set True only to regenerate Excel/figures from saved runs:
                                  # stops immediately if no saved runs are found (wrong folder) instead of retraining for hours
DETERMINISTIC = False             # True -> tf op determinism (slower, may fail on some ops)

# Auto-detection can be overridden: set to the exact column name, or "" to disable.
VM_COL   = None
TIME_COL = None

# No VM-id column in this file -> VM boundaries are inferred from the data itself.
SEGMENT_GAP_S = 900                  # break if time jumps > 15 min (or goes backwards)
SEGMENT_ON_CAPACITY_CHANGE = False   # your diagnostics showed capacity changes constantly inside a VM -> do NOT use

ONLY_MODELS       = None          # e.g. ["TCN-GRU","TCN-only (last-step)","CNN-GRU","GRU-only","LSTM"] to train fewer models (must include "TCN-GRU")
# ---- report outputs (Excel workbook + figures) ----
CHART_MODELS = ["LSTM", "GRU-only", "CNN-GRU", "TCN-only (last-step)", "TCN-GRU", "TCN-GRU-Attn (last-step)"]
CHART_READOUT_MODELS = ["TCN-only", "TCN-only (last-step)", "TCN-GRU (seq+GAP, no attn)", "TCN-GRU",
                        "TCN-GRU-Attn", "TCN-GRU-Attn (last-step)"]     # GAP vs last-step control figure
CHART_START, CHART_LEN = 0, 300
RUN_PROVISIONING = True                    # trace-driven provisioning simulation (energy vs SLA trade-off)
ZOOM_R2 = True                            # truncate the R2 axis so differences are visible (noted in the panel title)
RUN_CONTROLS      = True          # readout-control variants (see build_*_last / seq_gap below)
RUN_SENSITIVITY   = (SPLIT_MODE == "within_vm")   # lookback sensitivity (within-VM only, as in the paper)
SENS_LOOKBACKS    = [10, 20, 60]    # L=30 already exists in the main run (5 seeds)
SENS_SEEDS        = [42, 1, 2]

if QUICK_TEST:
    SEEDS, EPOCHS, TRAIN_STRIDE, SENS_SEEDS = [42], 3, 10, [42]
    OUT_DIR += "_quick"
os.makedirs(OUT_DIR, exist_ok=True)

RAW_FEATURES = ["Memory usage", "Disk read throughput", "Disk write throughput",
                "Network received throughput", "Network transmitted throughput"]

# ----------------------------- 1. LOAD + DIAGNOSE ----------
def _find_csv(path):
    """Use CSV_PATH if it exists; otherwise look for Bitbrains.csv in the working dir / next to the script."""
    cands = [path, os.path.join(os.getcwd(), "Bitbrains.csv")]
    try: cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Bitbrains.csv"))
    except NameError: pass                                  # __file__ undefined in notebooks
    for c in cands:
        if os.path.isfile(c):
            print("CSV file:", c); return c
    here = [f for f in os.listdir(os.getcwd()) if f.lower().endswith(".csv")]
    raise FileNotFoundError(
        f"Bitbrains.csv not found.\n  tried: {cands}\n  working dir: {os.getcwd()}\n"
        f"  csv files in working dir: {here or 'none'}\n"
        "  -> set CSV_PATH to the real location (use r\"...\" on Windows) or copy the file into the working dir.")

CSV_PATH = _find_csv(CSV_PATH)
df_raw = pd.read_csv(CSV_PATH)
df_raw.columns = df_raw.columns.str.strip()
print("=" * 60, "\nDATA DIAGNOSTICS\n", "=" * 60)
print("shape:", df_raw.shape)
print("columns:", list(df_raw.columns))

def detect(cols, keys, exclude=()):
    for c in cols:
        lc = c.lower()
        if c in exclude: continue
        if any(k in lc for k in keys): return c
    return None

if VM_COL is None:
    VM_COL = detect(df_raw.columns, ["vm", "machine", "host", "node"])
if TIME_COL is None:
    TIME_COL = detect(df_raw.columns, ["timestamp", "time", "date"])
VM_COL = VM_COL or None
TIME_COL = TIME_COL or None
print(f"VM column detected   : {VM_COL}")
print(f"Time column detected : {TIME_COL}  (CONFIRM both manually!)")

df_raw["CPU"] = df_raw["CPU usage"] / df_raw["CPU capacity provisioned"] * 100
print("\nNaN per column (before dropna):\n", df_raw[RAW_FEATURES + ["CPU usage", "CPU capacity provisioned", "CPU"]].isna().sum().to_string())
print("rows with CPU capacity <= 0:", int((df_raw["CPU capacity provisioned"] <= 0).sum()),
      "| inf in CPU:", int(np.isinf(df_raw["CPU"]).sum()))
n0 = len(df_raw)
CAP_COLS = [c for c in ("CPU capacity provisioned", "Memory capacity provisioned") if c in df_raw.columns]
keep = RAW_FEATURES + ["CPU"] + CAP_COLS + [c for c in (VM_COL, TIME_COL) if c]
df_raw = df_raw[keep].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
print(f"rows before/after dropna: {n0} / {len(df_raw)}  (removed {n0-len(df_raw)})")

if TIME_COL:
    t = df_raw[TIME_COL]
    if not np.issubdtype(t.dtype, np.number):
        t = pd.to_datetime(t, errors="coerce").astype("int64") // 10**9
    df_raw["_t"] = t.values
    dt = df_raw["_t"].diff()
    print("most common time deltas (s):\n", dt.value_counts().head(6))
    # NOTE: file order is kept (NO global sort by time: that would interleave VMs).
    brk_reset = (dt <= 0)                      # time goes backwards/repeats => new VM
    brk_time = brk_reset | (dt > SEGMENT_GAP_S) # also break on long gaps (inside a VM)
    brk_cap = pd.Series(False, index=df_raw.index)
    if SEGMENT_ON_CAPACITY_CHANGE:
        for c in CAP_COLS:
            brk_cap |= df_raw[c].diff().fillna(0).ne(0)
    brk = brk_time | brk_cap
    if VM_COL:
        brk |= df_raw[VM_COL].ne(df_raw[VM_COL].shift())
    df_raw["_seg"] = brk.cumsum()
    df_raw["_vm"] = (brk_reset | (df_raw[VM_COL].ne(df_raw[VM_COL].shift()) if VM_COL else False)).cumsum()
    print(f"time resets (=> new VM): {int(brk_reset.sum())} | all time breaks: {int(brk_time.sum())} "
          f"| capacity-change breaks: {int(brk_cap.sum())}")
    print(f"#VMs inferred (time resets + 1): {df_raw['_vm'].nunique()} | #segments: {df_raw['_seg'].nunique()}")
else:
    df_raw["_seg"] = 0
    df_raw["_vm"] = 0
sizes = df_raw.groupby("_seg").size()
print(f"#segments (inferred VMs): {len(sizes)} | rows/segment min/median/max: "
      f"{sizes.min()}/{int(sizes.median())}/{sizes.max()}")
print("largest 5 segments:", sizes.sort_values(ascending=False).head(5).tolist())
print("CONFIRM: does the segment count match the number of VMs you expect in the file?")

# ----------------------------- 2. FEATURES (per VM) --------
def engineer(g):
    g = g.copy()
    for c in RAW_FEATURES:
        g[f"{c}_lag1"] = g[c].shift(1)
        g[f"{c}_lag5"] = g[c].shift(5)
        g[f"{c}_rm5"]  = g[c].rolling(5).mean()   # backward-looking, includes current row
        g[f"{c}_rs5"]  = g[c].rolling(5).std()
    g["CPU_lag1"] = g["CPU"].shift(1)
    g["CPU_lag5"] = g["CPU"].shift(5)
    if INCLUDE_CPU_T:
        g["CPU_t"] = g["CPU"]                      # value at t, known when forecasting t+1
    return g.dropna()

groups = [g for _, g in df_raw.groupby("_seg", sort=False)]
eng = [engineer(g) for g in groups]
_n_empty = sum(len(e) == 0 for e in eng)
eng = [e for e in eng if len(e) > 0]          # tiny segments vanish after lag5/rolling5 dropna
print(f"segments: {len(groups)} | empty after feature engineering (dropped): {_n_empty} | kept: {len(eng)}")
_NON_FEAT = {"CPU", VM_COL, TIME_COL, "_t", "_seg", "_vm", *CAP_COLS}
ALL_FEATURES = [c for c in eng[0].columns if c not in _NON_FEAT]
print(f"#features = {len(ALL_FEATURES)} (expected {28 if INCLUDE_CPU_T else 27})")

# NOTE: the window ending at row i-1 predicts CPU[i].
#  INCLUDE_CPU_T=False (paper v1/v2): CPU[i-1] is NOT a feature (only CPU_lag1=CPU[i-2], CPU_lag5)
#     -> effectively a 2-step forecast; fair persistence baseline is y[i-2].
#  INCLUDE_CPU_T=True : CPU[i-1] IS a feature -> true one-step forecast; fair baseline is y[i-1].

# ----------------------------- 3. DATA PREP (cached, LAZY windows) ----
# Windows are NOT materialised (957k x 30 x 27 floats ~ 3 GB). We keep one scaled
# feature matrix per file and build each batch on the fly from row indices.
_cache = {}
def prepare_data(L):
    if L in _cache: return _cache[L]
    vm_ids = sorted({int(g["_vm"].iloc[0]) for g in eng})
    perm = np.random.RandomState(SPLIT_SEED).permutation(vm_ids)
    n_tr, n_va = int(len(perm) * 0.72), max(1, int(len(perm) * 0.08))
    vm_split = {int(v): ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
                for i, v in enumerate(perm)}
    min_rows = max(10 * L, 200)
    Xl, yl, trmask, ranges, off, skipped = [], [], [], {"train": [], "val": [], "test": []}, 0, 0
    for g in eng:
        n = len(g)
        if n < min_rows: skipped += 1; continue
        if SPLIT_MODE == "within_vm":
            a, b = int(n * 0.72), int(n * 0.80)
        else:
            a, b = {"train": (n, n), "val": (0, n), "test": (0, 0)}[vm_split[int(g["_vm"].iloc[0])]]
        Xl.append(g[ALL_FEATURES].values.astype(np.float32)); yl.append(g["CPU"].values.astype(np.float32))
        trmask.append(np.arange(n) < a)
        # target rows (global indices); window = rows [i-L, i) inside the same segment
        ranges["train"].append(np.arange(off + L, off + a))
        ranges["val"].append(np.arange(off + max(a, L), off + b))
        ranges["test"].append(np.arange(off + max(b, L), off + n))
        off += n
    Xraw, yraw, trm = np.concatenate(Xl), np.concatenate(yl), np.concatenate(trmask)
    print(f"[L={L}] mode={SPLIT_MODE} | segments used: {len(Xl)} | skipped (too short): {skipped} | rows used: {len(yraw)}")
    xs = MinMaxScaler().fit(Xraw[trm])                    # fitted on TRAIN rows only
    ys = MinMaxScaler().fit(yraw[trm].reshape(-1, 1))
    Xall = xs.transform(Xraw).astype(np.float32)
    yall = ys.transform(yraw.reshape(-1, 1)).flatten().astype(np.float32)
    view = np.lib.stride_tricks.sliding_window_view(Xall, L, axis=0)   # (N-L+1, F, L), no copy
    yview = np.lib.stride_tricks.sliding_window_view(yraw, L)
    w = np.exp(np.linspace(-3, 0, L)); w /= w.sum()
    D = {"L": L, "view": view, "y_scaler": ys, "thr": float(np.percentile(yraw[trm], OVERLOAD_PCT))}
    for k in ("train", "val", "test"):
        idx = np.concatenate(ranges[k]) if ranges[k] else np.array([], dtype=np.int64)
        D[k] = {"idx": idx, "y": yall[idx], "yr": yraw[idx],
                "p1": yraw[idx - 1], "p2": yraw[idx - 2],
                "ew": (yview[idx - L] @ w).astype(np.float32) if k == "test" else None}
    print(f"[L={L}] windows train/val/test = {len(D['train']['idx'])}/{len(D['val']['idx'])}/"
          f"{len(D['test']['idx'])} | overload threshold (p{OVERLOAD_PCT} of train CPU) = {D['thr']:.3f}%")
    _cache[L] = D
    return D

def get_X(D, idx):
    """Batch of windows (n, L, F) for target row indices idx."""
    return np.ascontiguousarray(D["view"][idx - D["L"]].transpose(0, 2, 1))

# ----------------------------- 4. MODELS -------------------
def tcn_block(x, filters=32, k=3, d=1, drop=0.1):
    o = Conv1D(filters, k, dilation_rate=d, padding="causal", activation="relu")(x)
    o = SpatialDropout1D(drop)(o)
    o = Conv1D(filters, k, dilation_rate=d, padding="causal", activation="relu")(o)
    o = SpatialDropout1D(drop)(o)
    if x.shape[-1] != filters:
        x = Conv1D(filters, 1, padding="same")(x)
    return Add()([x, o])

def _compile(inp, out):
    m = Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
    return m

def build_lstm(s):
    i = Input(s); x = LSTM(128, return_sequences=True)(i); x = Dropout(0.2)(x)
    x = LSTM(64)(x); x = Dropout(0.2)(x); x = Dense(32, activation="relu")(x)
    return _compile(i, Dense(1)(x))

def build_gru_only(s):
    i = Input(s); x = GRU(64)(i); x = Dropout(0.1)(x)
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_cnn_gru(s):   # plain (non-dilated, non-residual) CNN + GRU
    i = Input(s)
    x = Conv1D(32, 3, padding="causal", activation="relu")(i)
    x = Conv1D(32, 3, padding="causal", activation="relu")(x)
    x = GRU(64)(x); x = Dropout(0.1)(x)
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_tcn_only(s):
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2)
    x = GlobalAveragePooling1D()(x); x = Dense(32, activation="relu")(x)
    x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_tcn_gru(s):
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2)
    x = GRU(64)(x); x = Dropout(0.1)(x)
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_tcn_gru_attn(s):
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2)
    x = GRU(64, return_sequences=True)(x); x = Dropout(0.1)(x)
    a = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = LayerNormalization()(x + a); x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

# ---- CONTROL variants: isolate the READOUT (global-average-pool vs last time step) from the
# ---- architecture. TCN-only and TCN-GRU-Attn both use GAP (averages away the most recent
# ---- step); LSTM/GRU/CNN-GRU/TCN-GRU all read the last state. Results showed exactly that split.
def _last_step(x, L):
    return Flatten()(Cropping1D(cropping=(L - 1, 0))(x))

def build_tcn_only_last(s):
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2); x = _last_step(x, s[0])
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_tcn_gru_seq_gap(s):          # GRU(seq) + GAP, NO attention
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2)
    x = GRU(64, return_sequences=True)(x); x = Dropout(0.1)(x)
    x = GlobalAveragePooling1D()(x); x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

def build_tcn_gru_attn_last(s):        # attention + residual/LN, but LAST-step readout
    i = Input(s); x = tcn_block(i, d=1); x = tcn_block(x, d=2)
    x = GRU(64, return_sequences=True)(x); x = Dropout(0.1)(x)
    a = MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = LayerNormalization()(x + a); x = _last_step(x, s[0])
    x = Dense(32, activation="relu")(x); x = Dropout(0.1)(x)
    return _compile(i, Dense(1)(x))

MODELS = {
    "LSTM":            build_lstm,
    "GRU-only":        build_gru_only,
    "CNN-GRU":         build_cnn_gru,
    "TCN-only":        build_tcn_only,
    "TCN-GRU":         build_tcn_gru,
    "TCN-GRU-Attn":    build_tcn_gru_attn,
}
if RUN_CONTROLS:
    MODELS.update({"TCN-only (last-step)":      build_tcn_only_last,
                   "TCN-GRU (seq+GAP, no attn)": build_tcn_gru_seq_gap,
                   "TCN-GRU-Attn (last-step)":   build_tcn_gru_attn_last})
if ONLY_MODELS:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY_MODELS}

# ----------------------------- 5. METRICS ------------------
def reg_metrics(y, p):
    e = y - p
    return dict(MAE=float(np.mean(np.abs(e))),
                RMSE=float(np.sqrt(np.mean(e ** 2))),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))

def sla_metrics(y, p, thr):
    hi = y >= thr
    ph = p >= thr
    m = {}
    m["HiLoad_MAE"]  = float(np.mean(np.abs(y[hi] - p[hi]))) if hi.any() else np.nan
    m["HiLoad_RMSE"] = float(np.sqrt(np.mean((y[hi] - p[hi]) ** 2))) if hi.any() else np.nan
    m["Overload_Recall"]    = float((hi & ph).sum() / hi.sum()) if hi.any() else np.nan
    m["Overload_Precision"] = float((hi & ph).sum() / ph.sum()) if ph.any() else np.nan
    m["UnderProv_mean"] = float(np.mean(np.maximum(0, y - p)))   # mean shortfall (CPU %)
    m["OverProv_mean"]  = float(np.mean(np.maximum(0, p - y)))
    return m

def energy(y, p):
    pm = P_IDLE + (P_MAX - P_IDLE) * (np.clip(p, 0, 100) / 100.0)
    pen = 0.5 * np.abs(y - p)
    tot = np.sum((pm + pen) * PUE)
    worst = len(y) * P_MAX * PUE
    return dict(Saving_pct=float((worst - tot) / worst * 100),
                Saving_kWh=float((worst - tot) * SAMPLE_HOURS / 1000),
                n_samples=len(y))

def dm_test(y, p1, p2):
    """Diebold-Mariano on squared error, h=1, Newey-West. stat<0 => model1 better."""
    d = (y - p1) ** 2 - (y - p2) ** 2
    n = len(d); dm = d.mean(); dc = d - dm
    lag = int(n ** (1 / 3))
    lr = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        lr += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    stat = dm / np.sqrt(lr / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))

def latency(model, x1, xb):
    """Median latency of a compiled (tf.function) forward pass, after warm-up."""
    f = tf.function(lambda x: model(x, training=False))
    x1t, xbt = tf.constant(x1), tf.constant(xb)
    for _ in range(20): f(x1t).numpy()
    ts = []
    for _ in range(200):
        t0 = time.perf_counter(); f(x1t).numpy(); ts.append(time.perf_counter() - t0)
    f(xbt).numpy(); tb = []
    for _ in range(10):
        t0 = time.perf_counter(); f(xbt).numpy(); tb.append(time.perf_counter() - t0)
    return dict(Latency_ms_b1=float(np.median(ts) * 1e3),
                Throughput_ms_per_sample_b256=float(np.median(tb) / len(xb) * 1e3))

# ----------------------------- 6. EXPERIMENT ---------------
def set_seed(seed):
    K.clear_session(); gc.collect()
    tf.keras.utils.set_random_seed(seed)       # sets python, numpy, tf
    if DETERMINISTIC:
        tf.config.experimental.enable_op_determinism()

class WinSeq(tf.keras.utils.Sequence):
    """shuffle=True & stride>1 -> each epoch sees a fresh random 1/stride of the windows.
       shuffle=False & stride>1 -> fixed every-stride-th window (used for evaluation subsets)."""
    def __init__(self, D, split, batch, shuffle=False, seed=0, stride=1):
        super().__init__()
        self.D, self.batch, self.shuffle = D, batch, shuffle
        sl = slice(None) if (shuffle and stride > 1) else slice(None, None, stride)
        self.idx = D[split]["idx"][sl]; self.y = D[split]["y"][sl]; self.yr = D[split]["yr"][sl]
        self.n_use = len(self.idx) // stride if (shuffle and stride > 1) else len(self.idx)
        self.rng = np.random.RandomState(seed); self.order = np.arange(len(self.idx))
        if shuffle: self.rng.shuffle(self.order)
    def __len__(self): return int(np.ceil(self.n_use / self.batch))
    def __getitem__(self, i):
        o = self.order[i * self.batch:min((i + 1) * self.batch, self.n_use)]
        return get_X(self.D, self.idx[o]), self.y[o]
    def on_epoch_end(self):
        if self.shuffle: self.rng.shuffle(self.order)

def run_experiment(models, L, seeds, tag):
    D = prepare_data(L)
    te = D["test"]; ys, thr = D["y_scaler"], D["thr"]
    inv = lambda a: ys.inverse_transform(a.reshape(-1, 1)).flatten()
    y_real = te["yr"].astype(np.float64)
    shape = (L, len(ALL_FEATURES))
    va_seq = WinSeq(D, "val", BATCH); te_seq = WinSeq(D, "test", BATCH)
    tr_eval = WinSeq(D, "train", BATCH, stride=max(1, len(D["train"]["idx"]) // 100000))  # R2_train on <=100k windows
    x1 = get_X(D, te["idx"][:1]); xb = get_X(D, te["idx"][:BATCH])
    rows, preds = [], {}
    part_csv = f"{OUT_DIR}/partial_{tag}.csv"; pred_dir = f"{OUT_DIR}/preds_{tag}"
    os.makedirs(pred_dir, exist_ok=True)
    done = {}
    if os.path.exists(part_csv):
        for r in pd.read_csv(part_csv).to_dict("records"):
            fn = f"{pred_dir}/{r['Model']}_{int(r['Seed'])}.npy"
            if os.path.exists(fn): done[(r["Model"], int(r["Seed"]))] = (r, np.load(fn))
        print(f"RESUME: {len(done)} finished runs found in {part_csv}")
    if ABORT_IF_NO_RESUME and not done:
        raise SystemExit(f"ABORT: no saved runs found in {os.path.abspath(OUT_DIR)} -> wrong working directory? "
                         "(refusing to retrain from scratch; set ABORT_IF_NO_RESUME=False to allow it)")
    print("GPU devices:", tf.config.list_physical_devices("GPU") or "NONE (CPU only -> slow)")
    print(f"train windows per epoch (random 1/{TRAIN_STRIDE}): {len(D['train']['idx'])//TRAIN_STRIDE:,} | steps/epoch: {int(np.ceil(len(D['train']['idx'])//TRAIN_STRIDE/BATCH))}")

    for seed in seeds:
        for name, builder in models.items():
            if (name, seed) in done:
                r, pr = done[(name, seed)]; rows.append(r); preds[(name, seed)] = pr
                print(f"--- skip (already done): {name} seed {seed}"); continue
            print(f"\n>>> [{tag}] {name} | seed {seed} | L={L}")
            set_seed(seed)
            m = builder(shape)
            t0 = time.time()
            hist = m.fit(WinSeq(D, "train", BATCH, shuffle=True, seed=seed, stride=TRAIN_STRIDE),
                         validation_data=va_seq, epochs=EPOCHS, verbose=2,
                         callbacks=[EarlyStopping(patience=10, restore_best_weights=True),
                                    ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6)])
            train_time = time.time() - t0
            p_te = np.clip(inv(m.predict(te_seq, verbose=0).flatten()), 0, 100)
            p_tr = inv(m.predict(tr_eval, verbose=0).flatten())
            row = dict(tag=tag, Model=name, Seed=seed, Lookback=L,
                       Params=m.count_params(), Size_MB=m.count_params() * 4 / 1e6,
                       Epochs=len(hist.history["loss"]), Train_s=train_time,
                       R2_train=reg_metrics(tr_eval.yr, p_tr)["R2"])
            row.update(reg_metrics(y_real, p_te))
            row["dR2"] = row["R2_train"] - row["R2"]
            row.update(sla_metrics(y_real, p_te, thr))
            row.update({f"E_{k}": v for k, v in energy(y_real, p_te).items()})
            row.update(latency(m, x1, xb))
            rows.append(row); preds[(name, seed)] = p_te
            np.save(f"{pred_dir}/{name}_{seed}.npy", p_te)
            pd.DataFrame(rows).to_csv(part_csv, index=False)       # checkpoint after every run
            print(f"    R2={row['R2']:.4f} RMSE={row['RMSE']:.4f} MAE={row['MAE']:.4f} "
                  f"recall@p{OVERLOAD_PCT}={row['Overload_Recall']:.3f} params={row['Params']:,}")
            del m; K.clear_session(); gc.collect()
    return pd.DataFrame(rows), preds, y_real

def _flat_last(D, idx, k=5, chunk=50000):
    out = [get_X(D, idx[i:i + chunk])[:, -k:, :].reshape(len(idx[i:i + chunk]), -1)
           for i in range(0, len(idx), chunk)]
    return np.concatenate(out)

def baselines(L):
    D = prepare_data(L); te = D["test"]; tr = D["train"]
    y = te["yr"].astype(np.float64); thr = D["thr"]; ys = D["y_scaler"]
    sub = tr["idx"][::5]                                   # Ridge on last-5-step window, 20% of train
    rid = Ridge(alpha=1.0).fit(_flat_last(D, sub), tr["y"][::5])
    p_r = ys.inverse_transform(rid.predict(_flat_last(D, te["idx"])).reshape(-1, 1)).flatten()
    cands = {"Persistence y[t-1]" + (" (same info as NN)" if INCLUDE_CPU_T else " (uses info NN lacks)"): te["p1"],
             "Persistence y[t-2]" + ("" if INCLUDE_CPU_T else " (same info as NN)"):               te["p2"],
             "EWMA(window)":                             te["ew"],
             "Ridge(last 5 steps)":                      np.clip(p_r, 0, 100)}
    rows = []
    for k, p in cands.items():
        r = dict(Model=k); r.update(reg_metrics(y, p)); r.update(sla_metrics(y, p, thr))
        r.update({f"E_{a}": b for a, b in energy(y, p).items()}); rows.append(r)
    return pd.DataFrame(rows), {k: np.asarray(p, dtype=np.float64) for k, p in cands.items()}

# ----------------------------- 7. MAIN ---------------------
def write_env_info():
    import platform, sys, sklearn
    gpus = tf.config.list_physical_devices("GPU")
    info = [f"python      : {sys.version.split()[0]}",
            f"platform    : {platform.platform()}",
            f"cpu         : {platform.processor()}",
            f"tensorflow  : {tf.__version__}",
            f"keras       : {tf.keras.__version__}",
            f"numpy/pandas/sklearn/scipy: {np.__version__}/{pd.__version__}/{sklearn.__version__}/{__import__('scipy').__version__}",
            f"built with CUDA: {tf.test.is_built_with_cuda()}",
            f"GPU devices : {[g.name for g in gpus] or 'NONE -> everything (training AND latency) ran on CPU'}",
            f"SPLIT_MODE={SPLIT_MODE} SEEDS={SEEDS} EPOCHS={EPOCHS} TRAIN_STRIDE={TRAIN_STRIDE} "
            f"BATCH={BATCH} LOOKBACK={LOOKBACK} INCLUDE_CPU_T={INCLUDE_CPU_T}"]
    open(f"{OUT_DIR}/env_info.txt", "w", encoding="utf-8").write("\n".join(info))
    print("\n".join(info))
    return info

# ----------------------------- 7b. PROVISIONING SIMULATION (trace-driven) ----------
# Each test trace is treated as one VM served by a host share. A policy picks, for every 5-min step,
# the fraction c of the VM's provisioned CPU to keep powered ON (the rest sleeps), using a forecast
# made BEFORE the step. Demand d = actual CPU fraction. SLA violation = demand exceeds the powered share.
# All numbers are model-based (assumptions below) -> compare POLICIES at equal SLA, not absolute kWh.
SIM_HEADROOMS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]   # c = ceil(forecast*(1+h)) on a SIM_STEP grid
RUN_SIM_SENSITIVITY = True                         # re-run the simulation under different assumptions
SIM_SENS_H = 0.5                                   # fixed headroom used in the sensitivity table
SIM_SCENARIOS = {                                  # one-at-a-time changes around the default + two corner cases
    "base":            dict(),
    "cmin 0.05":       dict(cmin=0.05),
    "cmin 0.25":       dict(cmin=0.25),
    "sleep 0":         dict(sleep=0.0),
    "sleep 0.3":       dict(sleep=0.30),
    "wake 0":          dict(wake=0.0),
    "wake 5":          dict(wake=5.0),
    "P_idle 50":       dict(p_idle=50.0),
    "P_idle 125":      dict(p_idle=125.0),
    "step 0.10":       dict(step=0.10),
    "optimistic":      dict(cmin=0.05, sleep=0.0, wake=0.0),
    "pessimistic":     dict(cmin=0.25, sleep=0.30, wake=5.0),
}
SIM_REPORT_H = [0.25, 0.5, 1.0]                    # headrooms shown in the per-model energy table
SIM_TARGETS = [0.25, 0.5, 1.0, 2.0, 3.0]           # matched-service comparison at several unserved-demand % targets (interpolated)
                                                   # the chart uses the TIGHTEST target that the Reactive policy can still reach
SIM_STEP, SIM_CMIN = 0.05, 0.10                    # allocation granularity and minimum powered share
SLEEP_FRAC = 0.10                                  # sleeping share draws SLEEP_FRAC * P_idle
WAKE_SAMPLES = 1.0                                 # extra idle-power samples per newly activated share

def provision_sim(y_real, forecast, newseg, h=0.0, static=False, cmin=None, sleep=None, wake=None, p_idle=None, step=None):
    cmin = SIM_CMIN if cmin is None else cmin           # minimum powered share
    sleep = SLEEP_FRAC if sleep is None else sleep      # sleeping-share power as a fraction of P_idle
    wake = WAKE_SAMPLES if wake is None else wake       # idle-power samples paid per newly activated share
    p_idle = P_IDLE if p_idle is None else p_idle
    step = SIM_STEP if step is None else step           # allocation granularity
    d = np.clip(y_real, 0, 100) / 100.0
    if static:
        c = np.ones_like(d)
    else:
        f = np.clip(forecast, 0, 100) / 100.0
        c = np.clip(np.ceil(f * (1 + h) / step - 1e-9) * step, cmin, 1.0)
    served = np.minimum(d, c)
    p = c * p_idle + (P_MAX - p_idle) * served + (1 - c) * sleep * p_idle
    dc = np.diff(c, prepend=c[0]); dc[newseg] = 0.0            # no transition across VM boundaries
    wake_e = wake * p_idle * np.maximum(0.0, dc)
    kwh = float(np.sum((p + wake_e) * PUE) * SAMPLE_HOURS / 1000.0)
    return dict(Energy_kWh=kwh,
                SLA_viol_rate_pct=float((d > c + 1e-9).mean() * 100),
                Unserved_demand_pct=float(np.maximum(0, d - c).sum() / max(d.sum(), 1e-12) * 100),
                Mean_powered_share=float(c.mean()),
                Transitions_per_1000=float((np.abs(dc) > 1e-9).sum() / len(c) * 1000))

def run_provisioning(df, preds, y_real, bpreds, newseg, **prm):
    rows = []
    def add(policy, seed, fc, h, static=False):
        r = provision_sim(y_real, fc, newseg, h, static, **prm)
        r.update(Policy=policy, Seed=seed, Headroom=h); rows.append(r)
    add("Static (all capacity ON)", None, None, 0.0, static=True)
    for h in SIM_HEADROOMS:
        add("Oracle (perfect forecast)", None, y_real, h)
        for bname, bp in bpreds.items():
            tag = "Reactive: " if bname.startswith("Persistence y[t-1]") else "Baseline: "
            add(tag + bname, None, bp, h)
        for m in sorted(set(df.Model)):
            for s_ in sorted(df[df.Model == m].Seed.unique()):
                if (m, s_) in preds: add(m, int(s_), preds[(m, s_)], h)
    out = pd.DataFrame(rows)
    static_e = out[out.Policy.str.startswith("Static")].Energy_kWh.iloc[0]
    out["Saving_vs_static_pct"] = (1 - out.Energy_kWh / static_e) * 100
    return out

def _is_static(pol): return pol.startswith("Static")

def per_model_fixed_h(sim, hs):
    """Energy / saving / service level for EVERY policy at fixed headrooms (mean +- std over seeds)."""
    st = sim[sim.Policy.map(_is_static)].Energy_kWh.iloc[0]
    rows = []
    for h in hs:
        d = sim[(np.isclose(sim.Headroom, h)) & ~sim.Policy.map(_is_static)]
        react = d[d.Policy.str.startswith("Reactive")].Energy_kWh.mean()
        for pol, x in d.groupby("Policy"):
            rows.append(dict(Headroom=h, Policy=pol, n_runs=len(x),
                Energy_kWh_mean=x.Energy_kWh.mean(), Energy_kWh_std=x.Energy_kWh.std(ddof=1) if len(x) > 1 else 0.0,
                Saving_vs_static_pct_mean=x.Saving_vs_static_pct.mean(),
                Saving_vs_static_pct_std=x.Saving_vs_static_pct.std(ddof=1) if len(x) > 1 else 0.0,
                Saving_vs_reactive_pct_mean=(1 - x.Energy_kWh.mean() / react) * 100,
                SLA_viol_rate_pct_mean=x.SLA_viol_rate_pct.mean(),
                SLA_viol_rate_pct_std=x.SLA_viol_rate_pct.std(ddof=1) if len(x) > 1 else 0.0,
                Unserved_demand_pct_mean=x.Unserved_demand_pct.mean(),
                Unserved_demand_pct_std=x.Unserved_demand_pct.std(ddof=1) if len(x) > 1 else 0.0))
    return pd.DataFrame(rows)

def matched_sla(sim, target):
    """Energy each policy needs to reach the SAME service level (unserved demand <= target %),
       found by interpolating its energy-vs-unserved curve over the headroom sweep (per seed)."""
    st = sim[sim.Policy.map(_is_static)].Energy_kWh.iloc[0]
    d = sim[~sim.Policy.map(_is_static)].copy(); d["Seed"] = d.Seed.fillna(-1)
    per = []
    for (pol, sd), x in d.groupby(["Policy", "Seed"]):
        x = x.sort_values("Unserved_demand_pct"); xs, ys = x.Unserved_demand_pct.values, x.Energy_kWh.values
        if xs.max() <= target:   e = float(ys.min())                    # always meets the target
        elif xs.min() > target:  e = np.nan                             # cannot reach it within the sweep
        else:                    e = float(np.interp(target, xs, ys))
        per.append(dict(Policy=pol, Seed=sd, Energy_kWh=e))
    per = pd.DataFrame(per)
    react = per[per.Policy.str.startswith("Reactive")].Energy_kWh.mean()
    rows = []
    for pol, x in per.groupby("Policy"):
        ok = x.Energy_kWh.notna()
        e = x.Energy_kWh.mean() if ok.any() else np.nan
        rows.append(dict(Policy=pol, Target_unserved_pct=target, n_runs=len(x), n_reached_target=int(ok.sum()),
                         Energy_kWh_mean=e, Energy_kWh_std=x.Energy_kWh.std(ddof=1) if ok.sum() > 1 else 0.0,
                         Saving_vs_static_pct_mean=(1 - e / st) * 100 if ok.any() else np.nan,
                         Saving_vs_static_pct_std=(x.Energy_kWh.std(ddof=1) / st * 100) if ok.sum() > 1 else 0.0,
                         Saving_vs_reactive_pct_mean=(1 - e / react) * 100 if ok.any() and not np.isnan(react) else np.nan))
    return pd.DataFrame(rows)

def _tightest_target(mall):
    rea = mall[mall.Policy.str.startswith("Reactive") & (mall.n_reached_target > 0)]
    return float(rea.Target_unserved_pct.min()) if len(rea) else float(max(SIM_TARGETS))

def run_sim_sensitivity(df, preds, y_real, bpreds, newseg, models):
    """Repeat the whole provisioning simulation under each scenario of assumptions."""
    rows = []
    dsub = df[df.Model.isin(models)]
    for name, prm in SIM_SCENARIOS.items():
        sim = run_provisioning(dsub, preds, y_real, bpreds, newseg, **prm)
        fixed = per_model_fixed_h(sim, [SIM_SENS_H])
        mall = pd.concat([matched_sla(sim, t_) for t_ in SIM_TARGETS], ignore_index=True)
        tgt = _tightest_target(mall)
        m = mall[np.isclose(mall.Target_unserved_pct, tgt)][["Policy", "Target_unserved_pct", "n_reached_target",
              "Energy_kWh_mean", "Saving_vs_static_pct_mean", "Saving_vs_reactive_pct_mean"]]
        mg = fixed.merge(m, on="Policy", suffixes=("_fixedh", "_matched"))
        mg.insert(0, "Scenario", name); rows.append(mg)
    return pd.concat(rows, ignore_index=True)

def sim_sens_summary(sens, ref="TCN-GRU"):
    """Is the conclusion stable? per scenario: reference-model gain vs Reactive, how many models beat Reactive,
       and the rank correlation of the policy ranking with the base scenario."""
    nn = lambda pol: not pol.startswith(("Oracle", "Reactive", "Baseline"))
    base_name = list(SIM_SCENARIOS)[0]
    key = "Saving_vs_reactive_pct_mean_matched"
    b = sens[sens.Scenario == base_name].set_index("Policy")[key]
    rows = []
    for sc, x in sens.groupby("Scenario", sort=False):
        xi = x.set_index("Policy"); rea = xi[xi.index.str.startswith("Reactive")]
        rea_un = float(rea.Unserved_demand_pct_mean.iloc[0]) if len(rea) else np.nan
        common = [p for p in xi.index if p in b.index and not np.isnan(xi.loc[p, key]) and not np.isnan(b[p])]
        rho = stats.spearmanr(xi.loc[common, key], b[common]).correlation if len(common) > 2 else np.nan
        nnm = [p for p in xi.index if nn(p)]
        rows.append(dict(Scenario=sc, Matched_target_unserved_pct=float(xi.Target_unserved_pct.iloc[0]),
            Saving_vs_static_pct_range_over_policies=f"{xi.Saving_vs_static_pct_mean_matched.min():.2f}..{xi.Saving_vs_static_pct_mean_matched.max():.2f}",
            Ref_saving_vs_reactive_matched_pct=float(xi.loc[ref, key]) if ref in xi.index else np.nan,
            Ref_unserved_vs_reactive_fixedh_ratio=(float(xi.loc[ref, "Unserved_demand_pct_mean"]) / rea_un) if ref in xi.index and rea_un else np.nan,
            n_models_better_than_reactive_matched=int((xi.loc[nnm, key] > 0).sum()), n_models=len(nnm),
            Spearman_rank_vs_base=rho))
    return pd.DataFrame(rows)

def summarize_provisioning(sim):
    cols = ["Energy_kWh", "Saving_vs_static_pct", "SLA_viol_rate_pct", "Unserved_demand_pct",
            "Mean_powered_share", "Transitions_per_1000"]
    g = sim.groupby(["Policy", "Headroom"])[cols]
    m, s = g.mean(), g.std().fillna(0)
    m.columns = [c + "_mean" for c in cols]; s.columns = [c + "_std" for c in cols]
    return pd.concat([m, s], axis=1).reset_index()

# ----------------------------- 8. REPORTING (Excel + figures) ---------
_PALETTE = {"LSTM": "#2196F3", "GRU-only": "#9C27B0", "CNN-GRU": "#795548",
            "TCN-only": "#FF9800", "TCN-only (last-step)": "#FFB74D",
            "TCN-GRU": "#4CAF50", "TCN-GRU (seq+GAP, no attn)": "#81C784",
            "TCN-GRU-Attn": "#E53935", "TCN-GRU-Attn (last-step)": "#EF9A9A"}
_GAP_MODELS = {"TCN-only", "TCN-GRU (seq+GAP, no attn)", "TCN-GRU-Attn"}   # global-average-pool readout -> hatched bars
_FALLBACK = ["#607D8B", "#00BCD4", "#CDDC39", "#FF5722", "#3F51B5"]

def _color(name, i):
    return _PALETTE.get(name, _FALLBACK[i % len(_FALLBACK)])

def _base_row(bl, prefix):
    r = bl[bl.Model.str.startswith(prefix)]
    return None if r.empty else r.iloc[0]

def make_chart(df, preds, y_real, bl, orc, models, fname, title, seed=None, pers_pred=None):
    """Same layout as the original figure: prediction panel + R2 / RMSE / dR2 / energy bars
       (bars = mean over seeds, whiskers = std; dashed lines = simple baselines / oracle)."""
    models = [m for m in models if m in set(df.Model)]
    if not models: return
    seed = SEEDS[0] if seed is None else seed
    cols = ["R2", "RMSE", "dR2", "E_Saving_pct"]
    g = df.groupby("Model")[cols]
    mean, std = g.mean().loc[models], g.std().loc[models].fillna(0)
    colors = [_color(m, i) for i, m in enumerate(models)]
    pers, ridge = _base_row(bl, "Persistence y[t-1]"), _base_row(bl, "Ridge")

    fig = plt.figure(figsize=(18, 16))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    sl = slice(CHART_START, CHART_START + CHART_LEN)
    ax1.plot(y_real[sl], label="Actual", color="black", lw=2, zorder=5)
    if pers_pred is not None:
        ax1.plot(pers_pred[sl], label="Persistence y[t-1]", color="gray", lw=1.2, ls=":", zorder=4)
    for m, c in zip(models, colors):
        if (m, seed) in preds:
            ax1.plot(preds[(m, seed)][sl], label=m, color=c, lw=1.5, ls="--", alpha=0.85)
    ax1.set_title(f"Prediction Comparison — Test samples {CHART_START}-{CHART_START + CHART_LEN} (seed {seed})",
                  fontsize=13, fontweight="bold")
    ax1.set_xlabel("Sample Index", labelpad=6); ax1.set_ylabel("CPU Usage (%)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9, ncol=4, frameon=False)
    ax1.grid(True, alpha=0.3)

    def bars(ax, col, ttl, ylabel, fmt, ylim=None, hlines=()):
        x = np.arange(len(models))
        bs = ax.bar(x, mean[col].values, yerr=std[col].values, color=colors, edgecolor="white",
                    width=0.55, capsize=4, error_kw=dict(lw=1, ecolor="#333333"))
        for b_, m_ in zip(bs, models):
            if m_ in _GAP_MODELS: b_.set_hatch("//"); b_.set_edgecolor("#444444")
        lo, hi = ax.get_ylim() if not ylim else ylim
        if ylim: ax.set_ylim(*ylim)
        top = hi - lo
        for xi, (v, e) in enumerate(zip(mean[col].values, std[col].values)):
            ax.text(xi, v + e + 0.012 * top, fmt.format(v), ha="center", fontsize=9, fontweight="bold")
        for val, lab, ls in hlines:
            if val is not None and not np.isnan(val):
                ax.axhline(val, color="gray", ls=ls, lw=1.2)
                ax.text(1.01, val, f"{lab}\n{val:.4g}", transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=7.5, color="#444444")      # label outside the axes
        ax.set_title(ttl, fontweight="bold"); ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(models, rotation=18, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    hl = lambda col: [(None if pers is None else pers[col], "Persistence y[t-1]", "--"),
                      (None if ridge is None else ridge[col], "Ridge", ":")]
    if ZOOM_R2:
        lo = max(0.0, np.floor((float((mean["R2"] - std["R2"]).min()) - 0.06) * 20) / 20)
        r2_lim, r2_ttl = (lo, 1.0), "R² Score (higher = better; y-axis truncated)"
    else:
        r2_lim, r2_ttl = (0, 1.05), "R² Score (higher = better)"
    bars(fig.add_subplot(gs[1, 0]), "R2", r2_ttl, "R²", "{:.4f}", r2_lim, hl("R2"))
    bars(fig.add_subplot(gs[1, 1]), "RMSE", "RMSE (lower = better)", "RMSE", "{:.4f}", None, hl("RMSE"))
    bars(fig.add_subplot(gs[2, 0]), "dR2", "Overfitting Gap ΔR² (lower = better)", "ΔR²", "{:.4f}")
    bars(fig.add_subplot(gs[2, 1]), "E_Saving_pct", "Energy Saving % (analytical model)", "Saving %", "{:.2f}%",
         (0, 80), [(orc["Saving_pct"], "Oracle (pred = actual)", "--")])
    hatch_note = "; hatched = global-average-pool readout" if any(m in _GAP_MODELS for m in models) else ""
    plt.suptitle(f"{title}\n[{SPLIT_MODE}; mean ± std over {df.Seed.nunique()} seeds{hatch_note}]",
                 fontsize=15, fontweight="bold", y=0.995)
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figure ->", fname)

def make_sens_chart(sens_all, fname):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, metric in zip(axes, ["R2", "RMSE", "MAE"]):
        for i, m in enumerate(sorted(sens_all.Model.unique())):
            d = sens_all[sens_all.Model == m].groupby("Lookback")[metric].agg(["mean", "std"]).fillna(0)
            ax.errorbar(d.index, d["mean"], yerr=d["std"], marker="o", capsize=4, label=m, color=_color(m, i))
        ax.set_xlabel("Lookback window T (steps)"); ax.set_ylabel(metric); ax.set_title(metric, fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    plt.suptitle("Lookback sensitivity (mean ± std over seeds)", fontweight="bold")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figure ->", fname)


def make_provision_chart(prov, fname, models=None):
    """Energy vs SLA trade-off: one curve per policy, one point per headroom (mean over seeds)."""
    models = [m for m in (models or CHART_MODELS) if m in set(prov.Policy)]
    pols = ["Oracle (perfect forecast)"] + [p for p in prov.Policy.unique() if p.startswith("Reactive")] \
           + [p for p in prov.Policy.unique() if p.startswith("Baseline: Ridge")] + models
    sty = {"Oracle (perfect forecast)": ("black", "-", "o"), }
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
    for i, pol in enumerate(pols):
        d = prov[prov.Policy == pol].sort_values("Headroom")
        if d.empty: continue
        col, ls, mk = sty.get(pol, (("#777777" if pol.startswith(("Reactive", "Baseline")) else _color(pol, i)),
                                   ":" if pol.startswith(("Reactive", "Baseline")) else "-", "s"))
        axes[0].errorbar(d.Unserved_demand_pct_mean, d.Energy_kWh_mean, xerr=d.Unserved_demand_pct_std,
                         marker=mk, ms=5, lw=1.4, ls=ls, color=col, capsize=2, label=pol, alpha=0.9)
        axes[1].errorbar(d.Headroom, d.SLA_viol_rate_pct_mean, yerr=d.SLA_viol_rate_pct_std,
                         marker=mk, ms=5, lw=1.4, ls=ls, color=col, capsize=2, label=pol, alpha=0.9)
    st = prov[prov.Policy.str.startswith("Static")]
    axes[0].set_xlabel("Unserved demand (% of total demand)  — lower is better")
    axes[0].set_ylabel("Energy over the test set (kWh, model-based)")
    axes[0].set_title("Energy vs SLA trade-off (each point = one headroom; left-down is better)", fontweight="bold")
    axes[1].set_xlabel("Headroom h (capacity = forecast × (1+h))"); axes[1].set_ylabel("SLA violation rate (% of 5-min steps)")
    axes[1].set_title("SLA violations vs headroom", fontweight="bold")
    for ax in axes: ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    note = ("Static (all capacity ON) = %.0f kWh (off-scale).  " % st.Energy_kWh_mean.iloc[0]) if not st.empty else ""
    plt.suptitle(f"Provisioning simulation [{SPLIT_MODE}] — {note}"
                 f"min share {SIM_CMIN}, sleep {SLEEP_FRAC}×P_idle, wake {WAKE_SAMPLES} sample", fontweight="bold")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figure ->", fname)

def make_energy_chart(fixed, matched, fname, h_show=0.5, models=None):
    """Energy saving of EVERY policy: (left) at one fixed headroom, (right) at the same service level."""
    models = [m for m in (models or CHART_MODELS) if m in set(fixed.Policy)]
    allp = list(fixed.Policy.unique())
    pols = [p for p in allp if p.startswith("Oracle")] + [p for p in allp if p.startswith("Reactive")] \
           + [p for p in allp if p.startswith("Baseline: Ridge")] + models
    def col(p, i):
        return "#777777" if p.startswith(("Reactive", "Baseline")) else ("black" if p.startswith("Oracle") else _color(p, i))
    fig, axes = plt.subplots(1, 2, figsize=(21, 8))
    fx = fixed[np.isclose(fixed.Headroom, h_show)].set_index("Policy")
    pols_fx = [p for p in pols if p in fx.index]
    vals = fx.loc[pols_fx, "Saving_vs_static_pct_mean"].values; errs = fx.loc[pols_fx, "Saving_vs_static_pct_std"].values
    ax = axes[0]; x = np.arange(len(pols_fx))
    ax.bar(x, vals, yerr=errs, color=[col(p, i) for i, p in enumerate(pols_fx)], capsize=4, width=0.6, edgecolor="white")
    lo, hi = float(np.nanmin(vals - errs)) - 0.6, float(np.nanmax(vals + errs)) + 0.6
    ax.set_ylim(lo, hi)
    for xi, p in enumerate(pols_fx):
        ax.text(xi, vals[xi] + errs[xi] + 0.03 * (hi - lo),
                f"{vals[xi]:.2f}%\nunserved {fx.loc[p, 'Unserved_demand_pct_mean']:.2f}%",
                ha="center", fontsize=8)
    ax.set_title(f"Energy saving vs Static at fixed headroom h = {h_show}\n(label: saving % / unserved demand %; y-axis truncated)", fontweight="bold")
    ax.set_ylabel("Saving vs Static (%)")
    ax.set_xticks(x); ax.set_xticklabels(pols_fx, rotation=22, ha="right", fontsize=8); ax.grid(axis="y", alpha=0.3)

    mt = matched.set_index("Policy"); pols_mt = [p for p in pols if p in mt.index]
    vals = mt.loc[pols_mt, "Saving_vs_static_pct_mean"].values; errs = mt.loc[pols_mt, "Saving_vs_static_pct_std"].values
    ax = axes[1]; x = np.arange(len(pols_mt))
    ax.bar(x, np.nan_to_num(vals), yerr=np.nan_to_num(errs), color=[col(p, i) for i, p in enumerate(pols_mt)],
           capsize=4, width=0.6, edgecolor="white")
    ok = vals[~np.isnan(vals)]
    if len(ok):
        lo, hi = float(ok.min()) - 0.8, float(ok.max()) + 0.8; ax.set_ylim(lo, hi)
    for xi, p in enumerate(pols_mt):
        r = mt.loc[p]
        txt = "target not\nreached" if np.isnan(r.Saving_vs_static_pct_mean) else \
              f"{r.Saving_vs_static_pct_mean:.2f}%\n{int(r.n_reached_target)}/{int(r.n_runs)} reached"
        ax.text(xi, (vals[xi] if not np.isnan(vals[xi]) else lo) + errs[xi] + 0.03 * (hi - lo), txt, ha="center", fontsize=8)
    ax.set_title(f"Energy saving at the SAME service level (unserved demand ≤ {matched.Target_unserved_pct.iloc[0]}%)", fontweight="bold")
    ax.set_ylabel("Saving vs Static (%)")
    ax.set_xticks(x); ax.set_xticklabels(pols_mt, rotation=22, ha="right", fontsize=8); ax.grid(axis="y", alpha=0.3)
    plt.suptitle(f"Energy saving per model — trace-driven provisioning simulation [{SPLIT_MODE}; mean ± std over seeds; model-based]",
                 fontweight="bold")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figure ->", fname)

def make_sim_sens_chart(sens, fname, models=None):
    models = [m for m in (models or CHART_MODELS) if m in set(sens.Policy)]
    allp = list(sens.Policy.unique())
    pols = [p for p in allp if p.startswith("Oracle")] + [p for p in allp if p.startswith("Reactive")] \
           + [p for p in allp if p.startswith("Baseline: Ridge")] + models
    scen = list(dict.fromkeys(sens.Scenario))
    fig, axes = plt.subplots(1, 2, figsize=(22, 7.5), gridspec_kw=dict(wspace=0.12))
    for ax, key, ttl, center in [
            (axes[0], "Saving_vs_static_pct_mean_matched", "Saving vs Static (%) at the matched service level", None),
            (axes[1], "Saving_vs_reactive_pct_mean_matched", "Saving vs Reactive (%) at the matched service level", 0.0)]:
        M = sens.pivot_table(index="Policy", columns="Scenario", values=key, dropna=False).reindex(index=pols, columns=scen)
        arr = M.values.astype(float)
        if center is None:
            im = ax.imshow(arr, aspect="auto", cmap="YlGn", vmin=np.nanmin(arr) - 2, vmax=np.nanmax(arr) + 1)
        else:
            lim = max(0.5, np.nanmax(np.abs(arr)))
            im = ax.imshow(arr, aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(scen))); ax.set_xticklabels(scen, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels(pols if ax is axes[0] else [""] * len(pols), fontsize=9)   # labels once (left panel only)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, "–" if np.isnan(arr[i, j]) else f"{arr[i, j]:.1f}", ha="center", va="center", fontsize=8)
        ax.set_title(ttl, fontweight="bold"); plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    plt.suptitle(f"Sensitivity of the energy results to simulation assumptions [{SPLIT_MODE}; '–' = service target not reached]",
                 fontweight="bold")
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figure ->", fname)

def paired_tables(df, refs, bl):
    rows = []
    for ref in refs:
        for metric in ["RMSE", "MAE", "R2"]:
            piv = df.pivot_table(index="Seed", columns="Model", values=metric)
            if ref not in piv: continue
            sign = 1 if metric == "R2" else -1          # "better" = higher R2 / lower error
            for other in piv.columns:
                if other == ref: continue
                d = piv[ref] - piv[other]
                p = stats.ttest_rel(piv[ref], piv[other]).pvalue if len(d) > 1 else np.nan
                rows.append(dict(Ref=ref, Other=other, Metric=metric, Mean_diff=d.mean(), paired_t_p=p,
                                 Ref_better_in=int((sign * d > 0).sum()), n_seeds=len(d)))
            for _, b in bl.iterrows():
                if metric not in b: continue
                p = stats.ttest_1samp(piv[ref], b[metric]).pvalue if len(piv) > 1 else np.nan
                rows.append(dict(Ref=ref, Other="[baseline] " + b["Model"], Metric=metric,
                                 Mean_diff=piv[ref].mean() - b[metric], paired_t_p=p,
                                 Ref_better_in=int((sign * (piv[ref] - b[metric]) > 0).sum()), n_seeds=len(piv)))
    return pd.DataFrame(rows)

def export_excel(sheets, path):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        print("openpyxl is not installed -> run:  pip install openpyxl   (saving each sheet as CSV instead)")
        for k, v in sheets.items(): v.to_csv(f"{OUT_DIR}/sheet_{k}.csv", index=False)
        return
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, d in sheets.items():
            nm = name[:31]
            d.to_excel(w, sheet_name=nm, index=False)
            ws = w.sheets[nm]; ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 46)
    print("excel  ->", path)

def build_sheets(df, bl, orc, dm, summ_text, env_lines, sens_all=None):
    base_cols = ["MAE", "RMSE", "R2", "R2_train", "dR2", "HiLoad_MAE", "HiLoad_RMSE", "Overload_Recall",
                 "Overload_Precision", "UnderProv_mean", "OverProv_mean", "E_Saving_pct", "E_Saving_kWh",
                 "Params", "Size_MB", "Epochs", "Train_s", "Latency_ms_b1", "Throughput_ms_per_sample_b256"]
    base_cols = [c for c in base_cols if c in df.columns]
    agg = df.groupby("Model")[base_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_seeds", df.groupby("Model").Seed.nunique())
    S = {}
    S["Summary_numeric"] = agg.reset_index().round(6)
    S["Summary_mean±std"] = summ_text.reset_index()
    S["PerSeed"] = df
    S["Baselines"] = bl
    pers, ridge = _base_row(bl, "Persistence y[t-1]"), _base_row(bl, "Ridge")
    mm = df.groupby("Model")[["RMSE", "MAE", "R2"]].mean()
    sk = pd.DataFrame(index=mm.index)
    if pers is not None:
        sk["RMSE_skill_vs_persistence_%"] = (1 - mm["RMSE"] / pers["RMSE"]) * 100
        sk["MAE_skill_vs_persistence_%"] = (1 - mm["MAE"] / pers["MAE"]) * 100
    if ridge is not None:
        sk["RMSE_skill_vs_ridge_%"] = (1 - mm["RMSE"] / ridge["RMSE"]) * 100
        sk["MAE_skill_vs_ridge_%"] = (1 - mm["MAE"] / ridge["MAE"]) * 100
    S["Skill_vs_baselines"] = sk.reset_index().round(3)
    refs = ["TCN-GRU"] + (["TCN-only (last-step)"] if "TCN-only (last-step)" in set(df.Model) else [])
    S["Paired_tests_seeds"] = paired_tables(df, refs, bl).round(6)
    S["DM_tests_raw"] = dm
    S["DM_summary"] = (dm.groupby(["Ref", "Other"]).agg(mean_stat=("DM_stat", "mean"), n_seeds=("Seed", "count"),
                       seeds_p_lt_0_05=("p_value", lambda x: int((x < 0.05).sum())), max_p=("p_value", "max"))
                       .reset_index().round(6))
    en = df.groupby("Model")[["E_Saving_pct", "E_Saving_kWh"]].agg(["mean", "std"])
    en.columns = [f"{a}_{b}" for a, b in en.columns]; en = en.reset_index()
    extra = [dict(Model="ORACLE (pred = actual)", E_Saving_pct_mean=orc["Saving_pct"], E_Saving_kWh_mean=orc["Saving_kWh"])]
    extra += [dict(Model="[baseline] " + r["Model"], E_Saving_pct_mean=r["E_Saving_pct"], E_Saving_kWh_mean=r["E_Saving_kWh"])
              for _, r in bl.iterrows()]
    en = pd.concat([en, pd.DataFrame(extra)], ignore_index=True)
    en["n_test_samples"] = orc["n_samples"]
    S["Energy"] = en.round(6)
    S["Overfitting"] = agg[[c for c in agg.columns if c.split("_")[0] in ("R2", "dR2") or c.startswith("R2_train")]].reset_index().round(6)
    S["HighLoad_SLA"] = agg[[c for c in agg.columns if c.startswith(("HiLoad", "Overload", "UnderProv", "OverProv"))]].reset_index().round(6)
    S["Params_Latency"] = agg[[c for c in agg.columns if c.startswith(("Params", "Size_MB", "Epochs", "Train_s", "Latency", "Throughput"))]].reset_index().round(6)
    cfg = [dict(Item="split_mode", Value=SPLIT_MODE), dict(Item="seeds", Value=str(SEEDS)),
           dict(Item="epochs_cap", Value=EPOCHS), dict(Item="train_stride (random 1/k per epoch)", Value=TRAIN_STRIDE),
           dict(Item="batch", Value=BATCH), dict(Item="lookback", Value=LOOKBACK),
           dict(Item="include_CPU_t", Value=INCLUDE_CPU_T), dict(Item="overload_threshold", Value=f"p{OVERLOAD_PCT} of train CPU"),
           dict(Item="P_idle/P_max/PUE", Value=f"{P_IDLE}/{P_MAX}/{PUE}")]
    cfg += [dict(Item="env", Value=l) for l in env_lines]
    S["Config"] = pd.DataFrame(cfg)
    if sens_all is not None:
        sa = sens_all.groupby(["Lookback", "Model"])[["R2", "RMSE", "MAE", "Overload_Recall"]].agg(["mean", "std"])
        sa.columns = [f"{a}_{b}" for a, b in sa.columns]
        S["Sensitivity"] = sa.reset_index().round(6)
    return S

if __name__ == "__main__":
    env_lines = write_env_info()
    df, preds, y_real = run_experiment(MODELS, LOOKBACK, SEEDS, "main")
    df.to_csv(f"{OUT_DIR}/per_seed_results.csv", index=False)

    metric_cols = ["MAE", "RMSE", "R2", "R2_train", "dR2", "HiLoad_MAE", "HiLoad_RMSE",
                   "Overload_Recall", "Overload_Precision", "UnderProv_mean",
                   "E_Saving_pct", "Params", "Latency_ms_b1", "Train_s"]
    g = df.groupby("Model")[metric_cols]
    summ = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    summ.to_csv(f"{OUT_DIR}/summary_mean_std.csv")
    print("\n" + "=" * 60 + "\nSUMMARY (mean ± std over seeds)\n" + "=" * 60)
    print(summ.to_string())

    # Baselines + oracle energy (shows energy % does not depend on the model)
    bl, bpreds = baselines(LOOKBACK); bl.to_csv(f"{OUT_DIR}/baselines.csv", index=False)
    print("\nBASELINES\n", bl.round(4).to_string(index=False))
    orc = energy(y_real, y_real)
    print(f"\nORACLE energy (pred = actual): {orc['Saving_pct']:.3f}% | "
          f"{orc['Saving_kWh']:.1f} kWh over n={orc['n_samples']} samples")

    # Diebold-Mariano per seed: each reference model vs every other model and vs the baselines
    REFS = ["TCN-GRU"] + (["TCN-only (last-step)"] if "TCN-only (last-step)" in MODELS else [])
    dm_rows = []
    for ref in REFS:
        for other in MODELS:
            if other == ref: continue
            for s_ in SEEDS:
                st, p_ = dm_test(y_real, preds[(ref, s_)], preds[(other, s_)])
                dm_rows.append(dict(Ref=ref, Other=other, Seed=s_, DM_stat=st, p_value=p_))
        for bname, bp in bpreds.items():
            for s_ in SEEDS:
                st, p_ = dm_test(y_real, preds[(ref, s_)], bp)
                dm_rows.append(dict(Ref=ref, Other="[baseline] " + bname, Seed=s_, DM_stat=st, p_value=p_))
    dm = pd.DataFrame(dm_rows); dm.to_csv(f"{OUT_DIR}/dm_tests.csv", index=False)
    print("\nDM TEST (stat<0 => Ref better than Other):")
    print(dm.groupby(["Ref", "Other"]).agg(mean_stat=("DM_stat", "mean"),
          seeds_p_lt_0_05=("p_value", lambda x: int((x < 0.05).sum())),
          max_p=("p_value", "max")).round(4).to_string())

    # Wilcoxon on per-seed RMSE (needs >= 5 seeds)
    if len(SEEDS) >= 5:
        base = df[df.Model == "TCN-GRU"].sort_values("Seed")["RMSE"].values
        for other in MODELS:
            if other == "TCN-GRU": continue
            o = df[df.Model == other].sort_values("Seed")["RMSE"].values
            try: print(f"RMSE TCN-GRU vs {other}: paired-t p={stats.ttest_rel(base, o).pvalue:.4f} | "
                       f"Wilcoxon p={stats.wilcoxon(base, o).pvalue:.4f} (min possible with n={len(base)} seeds: "
                       f"{2 / 2 ** len(base):.4f})")
            except Exception as ex: print("Wilcoxon failed:", ex)

    sens, sens_all = None, None
    # Optional lookback sensitivity
    if RUN_SENSITIVITY:
        sens = []
        for L in SENS_LOOKBACKS:
            d, _, _ = run_experiment({"TCN-GRU": build_tcn_gru,
                                      "TCN-only (last-step)": build_tcn_only_last,
                                      "TCN-GRU-Attn (last-step)": build_tcn_gru_attn_last},
                                     L, SENS_SEEDS, f"sens_L{L}")
            sens.append(d)
        sens = pd.concat(sens); sens.to_csv(f"{OUT_DIR}/lookback_sensitivity.csv", index=False)
        print(sens.groupby(["Lookback", "Model"])[["R2", "RMSE", "MAE"]]
                  .agg(["mean", "std"]).round(4).to_string())

    # ---------------- Excel workbook + figures ----------------
    if sens is not None:
        _b = df[df.Model.isin(sens.Model.unique()) & df.Seed.isin(SENS_SEEDS)].copy(); _b["Lookback"] = LOOKBACK
        sens_all = pd.concat([sens, _b], ignore_index=True)
        make_sens_chart(sens_all, f"{OUT_DIR}/lookback_sensitivity.png")
    prov = sim = sim_sens = sim_sens_sum = None
    if RUN_PROVISIONING:
        _D = prepare_data(LOOKBACK); _newseg = np.r_[True, np.diff(_D["test"]["idx"]) != 1]
        sim = run_provisioning(df, preds, y_real, bpreds, _newseg); prov = summarize_provisioning(sim)
        sim.to_csv(f"{OUT_DIR}/provisioning_raw.csv", index=False); prov.to_csv(f"{OUT_DIR}/provisioning_summary.csv", index=False)
        make_provision_chart(prov, f"{OUT_DIR}/provisioning_tradeoff.png")
        fixed_h = per_model_fixed_h(sim, SIM_REPORT_H)
        matched_all = pd.concat([matched_sla(sim, t_) for t_ in SIM_TARGETS], ignore_index=True)
        _rea = matched_all[matched_all.Policy.str.startswith('Reactive') & (matched_all.n_reached_target > 0)]
        target_show = float(_rea.Target_unserved_pct.min()) if len(_rea) else float(max(SIM_TARGETS))
        matched = matched_all[np.isclose(matched_all.Target_unserved_pct, target_show)].reset_index(drop=True)
        fixed_h.to_csv(f"{OUT_DIR}/energy_per_model_fixed_h.csv", index=False); matched_all.to_csv(f"{OUT_DIR}/energy_per_model_matched_sla.csv", index=False)
        make_energy_chart(fixed_h, matched, f"{OUT_DIR}/energy_saving_per_model.png", h_show=SIM_REPORT_H[min(1, len(SIM_REPORT_H) - 1)])
        _st = sim[sim.Policy.map(_is_static)].Energy_kWh.iloc[0]
        print(f"\nENERGY PER MODEL — Static (all capacity ON) = {_st:.1f} kWh")
        for _h in SIM_REPORT_H:
            print(f"\n-- fixed headroom h = {_h} --")
            print(fixed_h[np.isclose(fixed_h.Headroom, _h)][["Policy", "Energy_kWh_mean", "Saving_vs_static_pct_mean",
                  "Saving_vs_reactive_pct_mean", "SLA_viol_rate_pct_mean", "Unserved_demand_pct_mean"]].round(3).to_string(index=False))
        print(f"\n-- same service level: unserved demand <= {target_show}% (tightest target Reactive reaches) --")
        print(matched[["Policy", "n_reached_target", "Energy_kWh_mean", "Saving_vs_static_pct_mean",
              "Saving_vs_reactive_pct_mean"]].round(3).to_string(index=False))
        if RUN_SIM_SENSITIVITY:
            _sm = [m for m in CHART_MODELS if m in set(df.Model)]
            sim_sens = run_sim_sensitivity(df, preds, y_real, bpreds, _newseg, _sm)
            sim_sens_sum = sim_sens_summary(sim_sens)
            sim_sens.to_csv(f"{OUT_DIR}/sim_sensitivity.csv", index=False); sim_sens_sum.to_csv(f"{OUT_DIR}/sim_sensitivity_summary.csv", index=False)
            make_sim_sens_chart(sim_sens, f"{OUT_DIR}/sim_sensitivity.png")
            print("\nSIMULATION-ASSUMPTION SENSITIVITY:")
            print(sim_sens_sum.round(3).to_string(index=False))
        print("\n-- saving vs Reactive (%) at every service-level target (NaN = target not reached) --")
        print(matched_all.pivot_table(index="Policy", columns="Target_unserved_pct", values="Saving_vs_reactive_pct_mean",
              dropna=False).round(3).to_string())
    sheets = build_sheets(df, bl, orc, dm, summ, env_lines, sens_all)
    if prov is not None:
        if sim_sens is not None:
            sheets["SimSens_summary"] = sim_sens_sum.round(5); sheets["SimSens_long"] = sim_sens.round(5)
        sheets["Energy_per_model_fixed_h"] = fixed_h.round(5)
        sheets["Energy_per_model_matchedSLA"] = matched_all.round(5)
        sheets["Provisioning_sim"] = prov.round(5); sheets["Provisioning_raw"] = sim.round(6)
        sheets["Provisioning_assumptions"] = pd.DataFrame([
            ("headrooms", str(SIM_HEADROOMS)), ("allocation_step", SIM_STEP), ("min_powered_share", SIM_CMIN),
            ("sleep_power", f"{SLEEP_FRAC} x P_idle"), ("wake_cost", f"{WAKE_SAMPLES} idle-power sample per newly activated share"),
            ("P_idle/P_max/PUE", f"{P_IDLE}/{P_MAX}/{PUE}"),
            ("SLA violation", "demand > powered share in a 5-min step"),
            ("forecast timing", "forecast for step t made before t (one-step-ahead)"),
            ("note", "model-based; compare policies at equal SLA, not absolute kWh")], columns=["Item", "Value"])
    export_excel(sheets, f"{OUT_DIR}/ablation_results.xlsx")
    _pers = next((v for k, v in bpreds.items() if k.startswith("Persistence y[t-1]")), None)
    make_chart(df, preds, y_real, bl, orc, CHART_MODELS, f"{OUT_DIR}/ablation_chart.png",
               "Ablation Study — Independent Training per Variant", pers_pred=_pers)
    make_chart(df, preds, y_real, bl, orc, CHART_READOUT_MODELS, f"{OUT_DIR}/ablation_chart_readout_control.png",
               "Readout control: global-average-pool vs last-step readout", pers_pred=_pers)

    print(f"\nDone. Files in ./{OUT_DIR}")


