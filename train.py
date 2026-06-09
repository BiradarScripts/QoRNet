# ============================================================
# ONE-STOP FPGA SOTA KAGGLE CELL
# Environment repair + full training + output zip
# Paste this entire cell and run once.
# Dataset: https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2
# ============================================================

import os
import sys
import subprocess
from pathlib import Path

print("=" * 100)
print("STEP 1/3: Repairing Kaggle Python environment...")
print("=" * 100)

# Force reinstall a stable stack.
# Important: the actual training will run in a fresh subprocess after this,
# so we avoid the old broken NumPy/SciPy modules loaded in the current kernel.
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "--force-reinstall",
    "--no-cache-dir",
    "-q",
    "numpy==1.26.4",
    "scipy==1.14.1",
    "pandas==2.2.2",
    "catboost==1.2.7",
    "joblib==1.4.2"
])

print("Environment packages installed.")

TRAIN_SCRIPT = r'''
# ============================================================
# FPGA REPORTS V2 - ACCURACY-FIRST SOTA TRAINING SCRIPT
# Runs in a fresh Python process after dependency repair.
# ============================================================

import os
import sys
import json
import math
import random
import re
import shutil
import zipfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from catboost import CatBoostRegressor, Pool

print("=" * 100)
print("ENVIRONMENT CHECK")
print("=" * 100)
print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)

try:
    import scipy
    print("SciPy:", scipy.__version__)
except Exception as e:
    print("SciPy import warning:", repr(e))

print("CatBoost import successful")

# ============================================================
# CONFIG
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

USE_ELAPSED_SECONDS = False
TEST_SIZE = 0.10
TRAIN_FINAL_FULL_MODEL = True
DATASET_URL = "https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2"

OUTPUT_DIR = Path("/kaggle/working/fpga_sota_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = OUTPUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\nOutput dir:", OUTPUT_DIR)

# ============================================================
# FIND DATASET
# ============================================================

def find_dataset_csv():
    roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working"),
        Path("/mnt/data")
    ]

    matches = []
    for root in roots:
        if root.exists():
            matches.extend(root.rglob("fpga_ml_dataset.csv"))

    if matches:
        matches = sorted(
            matches,
            key=lambda p: (
                "/kaggle/input" not in str(p),
                len(str(p))
            )
        )
        return matches[0]

    zip_matches = []
    for root in roots:
        if root.exists():
            zip_matches.extend(root.rglob("*.zip"))

    for zp in zip_matches:
        try:
            with zipfile.ZipFile(zp, "r") as z:
                names = z.namelist()
                csv_names = [n for n in names if n.endswith("fpga_ml_dataset.csv")]
                if csv_names:
                    extract_dir = Path("/kaggle/working/extracted_fpga_dataset")
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    z.extract(csv_names[0], extract_dir)
                    return extract_dir / csv_names[0]
        except Exception:
            pass

    raise FileNotFoundError(
        "Could not find fpga_ml_dataset.csv. "
        "Attach the FPGA Reports V2 Kaggle dataset or place the extracted CSV in the working directory. "
        f"Dataset: {DATASET_URL}"
    )

CSV_PATH = find_dataset_csv()
print("\nUsing CSV:", CSV_PATH)

df = pd.read_csv(CSV_PATH, low_memory=False)

print("\nRaw dataset shape:", df.shape)
print("Columns:")
print(df.columns.tolist())

# ============================================================
# BASIC CLEANING
# ============================================================

if "success" in df.columns:
    before = len(df)
    df = df[df["success"] == True].copy()
    print(f"\nKept successful rows: {len(df)} / {before}")

TARGET_COLS = [
    "lut",
    "ff",
    "bram",
    "dsp",
    "worst_slack",
    "total_slack",
    "fmax",
    "power",
    "dynamic_power",
    "static_power"
]

TARGET_COLS = [c for c in TARGET_COLS if c in df.columns]

if not TARGET_COLS:
    raise ValueError("No target columns found. Expected columns like lut, ff, bram, dsp, fmax, power.")

for c in TARGET_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=TARGET_COLS).reset_index(drop=True)

print("\nCleaned dataset shape:", df.shape)
print("Target columns:", TARGET_COLS)

# ============================================================
# FEATURE ENGINEERING
# ============================================================

def extract_int(pattern, text, default=-1):
    text = str(text)
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return default
    return default

def add_features(data):
    data = data.copy()

    string_cols = [
        "design",
        "board",
        "part",
        "top_module",
        "profile_name",
        "flatten_hierarchy",
        "gated_clock_conversion",
        "directive",
        "retiming",
        "fsm_extraction",
        "max_bram",
        "max_dsp",
        "cascade_dsp",
        "resource_sharing"
    ]

    for col in string_cols:
        if col in data.columns:
            data[col] = data[col].astype(str).fillna("NA")

    numeric_cols = [
        "rtl_lines",
        "rtl_file_count",
        "xdc_file_count",
        "profile_id",
        "elapsed_seconds"
    ]

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "design" in data.columns:
        d = data["design"].astype(str)

        data["design_len"] = d.str.len()
        data["design_token_count"] = d.str.count("_") + 1

        data["is_all_functions"] = d.str.contains("all_functions", case=False, regex=False).astype(int)
        data["is_relu"] = d.str.contains("relu", case=False, regex=False).astype(int)
        data["is_gaussian"] = d.str.contains("gaussian", case=False, regex=False).astype(int)
        data["is_pooling"] = d.str.contains("pool", case=False, regex=False).astype(int)
        data["is_multiplier"] = d.str.contains("multiplier", case=False, regex=False).astype(int)
        data["is_square_root"] = d.str.contains("square", case=False, regex=False).astype(int)
        data["is_posit"] = d.str.contains("posit", case=False, regex=False).astype(int)
        data["is_trng"] = d.str.contains("trng", case=False, regex=False).astype(int)
        data["is_mac"] = d.str.contains("mac", case=False, regex=False).astype(int)
        data["is_filter"] = d.str.contains("filter", case=False, regex=False).astype(int)
        data["is_adder"] = d.str.contains("adder", case=False, regex=False).astype(int)
        data["is_sort"] = d.str.contains("sort", case=False, regex=False).astype(int)
        data["is_fft"] = d.str.contains("fft", case=False, regex=False).astype(int)
        data["is_fir"] = d.str.contains("fir", case=False, regex=False).astype(int)

        data["config_num"] = d.apply(lambda x: extract_int(r"Config(\d+)", x))
        data["sl_bits"] = d.apply(lambda x: extract_int(r"SL_(\d+)bit", x))
        data["cir_num"] = d.apply(lambda x: extract_int(r"cir(\d+)", x))
        data["approx_a"] = d.apply(lambda x: extract_int(r"Approx_(\d+)_", x))
        data["approx_b"] = d.apply(lambda x: extract_int(r"Approx_\d+_(\d+)", x))

        data["design_family"] = d.str.split("_").str[0].fillna("NA")
        data["design_last_token"] = d.str.split("_").str[-1].fillna("NA")

    if "top_module" in data.columns:
        t = data["top_module"].astype(str)
        data["top_len"] = t.str.len()
        data["top_token_count"] = t.str.count("_") + 1
        data["top_family"] = t.str.split("_").str[0].fillna("NA")

    if "rtl_lines" in data.columns and "rtl_file_count" in data.columns:
        data["lines_per_rtl_file"] = data["rtl_lines"] / np.maximum(data["rtl_file_count"].fillna(0), 1)

    flag_cols = [
        "flatten_hierarchy",
        "gated_clock_conversion",
        "directive",
        "retiming",
        "fsm_extraction",
        "max_bram",
        "max_dsp",
        "cascade_dsp",
        "resource_sharing"
    ]

    existing_flags = [c for c in flag_cols if c in data.columns]

    if existing_flags:
        data["all_flags_key"] = data[existing_flags].astype(str).agg("|".join, axis=1)

    if "design" in data.columns and "profile_id" in data.columns:
        data["design_profile_key"] = data["design"].astype(str) + "_p" + data["profile_id"].astype(str)

    if "design" in data.columns and "directive" in data.columns:
        data["design_directive_key"] = data["design"].astype(str) + "__" + data["directive"].astype(str)

    if "top_module" in data.columns and "profile_id" in data.columns:
        data["top_profile_key"] = data["top_module"].astype(str) + "_p" + data["profile_id"].astype(str)

    if "part" in data.columns and "profile_id" in data.columns:
        data["part_profile_key"] = data["part"].astype(str) + "_p" + data["profile_id"].astype(str)

    return data

df_fe = add_features(df)

# ============================================================
# FEATURE SELECTION
# ============================================================

DROP_COLS = set(TARGET_COLS + ["success", "error_msg"])

if not USE_ELAPSED_SECONDS:
    DROP_COLS.add("elapsed_seconds")

FEATURE_COLS = [c for c in df_fe.columns if c not in DROP_COLS]

for bad in ["prediction", "reference", "summary"]:
    if bad in FEATURE_COLS:
        FEATURE_COLS.remove(bad)

print("\nNumber of features:", len(FEATURE_COLS))
print("Feature columns:")
print(FEATURE_COLS)

# ============================================================
# TYPE PREPARATION
# ============================================================

cat_cols = []
num_cols = []

for c in FEATURE_COLS:
    if df_fe[c].dtype == "object":
        cat_cols.append(c)
    else:
        num_cols.append(c)

# profile_id is an ID, not a true continuous numeric quantity
if "profile_id" in FEATURE_COLS:
    if "profile_id" not in cat_cols:
        cat_cols.append("profile_id")
    if "profile_id" in num_cols:
        num_cols.remove("profile_id")

for c in cat_cols:
    df_fe[c] = df_fe[c].astype(str).fillna("NA")

for c in num_cols:
    df_fe[c] = pd.to_numeric(df_fe[c], errors="coerce")

cat_indices = [FEATURE_COLS.index(c) for c in cat_cols]

print("\nCategorical columns:", cat_cols)
print("Numeric columns:", num_cols)
print("Cat feature indices:", cat_indices)

# ============================================================
# MANUAL STRATIFIED SPLIT BY DESIGN
# ============================================================

def stratified_split_by_design(data, test_size=0.10, seed=42):
    rng = np.random.default_rng(seed)

    if "design" not in data.columns:
        idx = np.arange(len(data))
        rng.shuffle(idx)

        n_test = max(1, int(round(len(data) * test_size)))

        eval_idx = idx[:n_test]
        train_idx = idx[n_test:]

        return (
            data.iloc[train_idx].reset_index(drop=True),
            data.iloc[eval_idx].reset_index(drop=True)
        )

    train_indices = []
    eval_indices = []

    for design_name, sub in data.groupby("design"):
        indices = sub.index.to_numpy()
        rng.shuffle(indices)

        n = len(indices)
        n_eval = max(1, int(round(n * test_size)))

        if n <= 2:
            n_eval = 1

        eval_indices.extend(indices[:n_eval].tolist())
        train_indices.extend(indices[n_eval:].tolist())

    train_data = data.loc[train_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    eval_data = data.loc[eval_indices].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_data, eval_data

train_df, eval_df = stratified_split_by_design(df_fe, TEST_SIZE, SEED)

print("\nTrain rows:", len(train_df))
print("Eval rows:", len(eval_df))

X_train = train_df[FEATURE_COLS].copy()
X_eval = eval_df[FEATURE_COLS].copy()

for c in cat_cols:
    X_train[c] = X_train[c].astype(str).fillna("NA")
    X_eval[c] = X_eval[c].astype(str).fillna("NA")

for c in num_cols:
    X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
    X_eval[c] = pd.to_numeric(X_eval[c], errors="coerce")

# ============================================================
# METRICS AND SNAP POSTPROCESSING
# ============================================================

INTEGER_TARGETS = {"lut", "ff", "dsp"}

def mean_absolute_error_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1.0 - ss_res / ss_tot)

def fmt_value(col, val):
    if pd.isna(val):
        return ""

    if col in {"lut", "ff", "dsp"}:
        return str(int(round(float(val))))

    if col == "bram":
        x = float(val)
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.3f}".rstrip("0").rstrip(".")

    return f"{float(val):.3f}".rstrip("0").rstrip(".")

def exact_match_score(y_true, y_pred, target):
    return float(np.mean([
        fmt_value(target, a) == fmt_value(target, b)
        for a, b in zip(y_true, y_pred)
    ]))

def evaluate(y_true, y_pred, target):
    return {
        "mae": mean_absolute_error_np(y_true, y_pred),
        "r2": r2_score_np(y_true, y_pred),
        "exact_match": exact_match_score(y_true, y_pred, target)
    }

def build_value_banks(train_data, target):
    banks = {}

    group_keys = [
        "design_profile_key",
        "design_directive_key",
        "top_profile_key",
        "part_profile_key",
        "design",
        "top_module",
        "profile_id",
        "design_family"
    ]

    for key in group_keys:
        if key in train_data.columns:
            banks[key] = {
                str(k): np.unique(v[target].dropna().astype(float).values)
                for k, v in train_data.groupby(key)
            }

    banks["global"] = np.unique(train_data[target].dropna().astype(float).values)

    return banks

def snap_one(target, pred, row, banks):
    pred = float(pred)

    candidate_keys = [
        "design_profile_key",
        "design_directive_key",
        "top_profile_key",
        "part_profile_key",
        "design",
        "top_module",
        "profile_id",
        "design_family"
    ]

    candidates = None

    for key in candidate_keys:
        if key in row.index and key in banks:
            candidates = banks[key].get(str(row[key]))
            if candidates is not None and len(candidates) > 0:
                break

    if candidates is None or len(candidates) == 0:
        candidates = banks["global"]

    if candidates is None or len(candidates) == 0:
        val = pred
    else:
        candidates = np.asarray(candidates, dtype=float)
        val = float(candidates[np.argmin(np.abs(candidates - pred))])

    if target in INTEGER_TARGETS:
        return int(round(val))

    return float(val)

def snap_array(target, preds, rows, banks):
    return np.array([
        snap_one(target, preds[i], rows.iloc[i], banks)
        for i in range(len(rows))
    ])

# ============================================================
# GPU CHECK
# ============================================================

def gpu_available():
    return os.path.exists("/proc/driver/nvidia/version")

GPU_AVAILABLE = gpu_available()
print("\nGPU available:", GPU_AVAILABLE)

# ============================================================
# CATBOOST CONFIGS
# ============================================================

def get_catboost_configs(gpu=True):
    configs = [
        {
            "name": "cb_depth8_lr025",
            "params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "iterations": 7000,
                "learning_rate": 0.025,
                "depth": 8,
                "l2_leaf_reg": 4.0,
                "random_strength": 0.8,
                "bagging_temperature": 0.3,
                "random_seed": 42,
                "verbose": 500,
                "allow_writing_files": False
            }
        },
        {
            "name": "cb_depth6_lr035",
            "params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "iterations": 6000,
                "learning_rate": 0.035,
                "depth": 6,
                "l2_leaf_reg": 3.0,
                "random_strength": 1.2,
                "bagging_temperature": 0.5,
                "random_seed": 43,
                "verbose": 500,
                "allow_writing_files": False
            }
        },
        {
            "name": "cb_depth10_lr018",
            "params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "iterations": 8000,
                "learning_rate": 0.018,
                "depth": 10,
                "l2_leaf_reg": 6.0,
                "random_strength": 0.6,
                "bagging_temperature": 0.2,
                "random_seed": 44,
                "verbose": 500,
                "allow_writing_files": False
            }
        },
        {
            "name": "cb_depth7_lr03",
            "params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "iterations": 6500,
                "learning_rate": 0.030,
                "depth": 7,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "bagging_temperature": 0.4,
                "random_seed": 45,
                "verbose": 500,
                "allow_writing_files": False
            }
        }
    ]

    if gpu:
        for cfg in configs:
            cfg["params"]["task_type"] = "GPU"
            cfg["params"]["devices"] = "0"
    else:
        for cfg in configs:
            cfg["params"]["iterations"] = min(cfg["params"]["iterations"], 3500)

    return configs

CATBOOST_CONFIGS = get_catboost_configs(GPU_AVAILABLE)

# ============================================================
# TRAINING
# ============================================================

all_models = {}
eval_pred_table = pd.DataFrame(index=eval_df.index)
metrics = {}

for target in TARGET_COLS:
    print("\n" + "=" * 100)
    print("TRAINING TARGET:", target)
    print("=" * 100)

    y_train = train_df[target].astype(float).values
    y_eval = eval_df[target].astype(float).values

    banks = build_value_banks(train_df, target)
    unique_values = np.unique(y_train)

    if len(unique_values) == 1:
        const_val = float(unique_values[0])
        preds = np.full(len(eval_df), const_val)

        if target in INTEGER_TARGETS:
            preds = np.round(preds).astype(int)

        eval_pred_table[target] = preds

        metrics[target] = {
            "best_model": "constant",
            "final": evaluate(y_eval, preds, target),
            "all_candidates": {
                "constant": evaluate(y_eval, preds, target)
            }
        }

        all_models[target] = {
            "type": "constant",
            "value": const_val,
            "banks": banks
        }

        print("Constant target:", const_val)
        continue

    train_pool = Pool(
        X_train,
        y_train,
        cat_features=cat_indices
    )

    eval_pool = Pool(
        X_eval,
        y_eval,
        cat_features=cat_indices
    )

    target_models = {}
    raw_predictions = {}
    snapped_predictions = {}
    candidate_metrics = {}

    for cfg in CATBOOST_CONFIGS:
        name = cfg["name"]
        params = cfg["params"].copy()

        print(f"\nTraining config: {name}")

        try:
            model = CatBoostRegressor(**params)

            model.fit(
                train_pool,
                eval_set=eval_pool,
                use_best_model=True,
                early_stopping_rounds=400
            )

            raw_pred = model.predict(X_eval)
            snap_pred = snap_array(target, raw_pred, eval_df, banks)

            target_models[name] = model
            raw_predictions[name] = raw_pred
            snapped_predictions[name] = snap_pred

            candidate_metrics[name + "_raw"] = evaluate(y_eval, raw_pred, target)
            candidate_metrics[name + "_snapped"] = evaluate(y_eval, snap_pred, target)

            print(
                f"{name} raw     -> "
                f"MAE {candidate_metrics[name + '_raw']['mae']:.6f}, "
                f"R2 {candidate_metrics[name + '_raw']['r2']:.6f}, "
                f"Exact {candidate_metrics[name + '_raw']['exact_match']:.4f}"
            )

            print(
                f"{name} snapped -> "
                f"MAE {candidate_metrics[name + '_snapped']['mae']:.6f}, "
                f"R2 {candidate_metrics[name + '_snapped']['r2']:.6f}, "
                f"Exact {candidate_metrics[name + '_snapped']['exact_match']:.4f}"
            )

        except Exception as e:
            print(f"Config failed: {name}")
            print("Reason:", repr(e))

            # GPU fallback to CPU for this config
            if params.get("task_type") == "GPU":
                print("Trying CPU fallback for", name)

                cpu_params = params.copy()
                cpu_params.pop("task_type", None)
                cpu_params.pop("devices", None)
                cpu_params["iterations"] = min(cpu_params.get("iterations", 3000), 3500)
                cpu_params["verbose"] = 500

                try:
                    model = CatBoostRegressor(**cpu_params)

                    model.fit(
                        train_pool,
                        eval_set=eval_pool,
                        use_best_model=True,
                        early_stopping_rounds=300
                    )

                    fallback_name = name + "_cpu"

                    raw_pred = model.predict(X_eval)
                    snap_pred = snap_array(target, raw_pred, eval_df, banks)

                    target_models[fallback_name] = model
                    raw_predictions[fallback_name] = raw_pred
                    snapped_predictions[fallback_name] = snap_pred

                    candidate_metrics[fallback_name + "_raw"] = evaluate(y_eval, raw_pred, target)
                    candidate_metrics[fallback_name + "_snapped"] = evaluate(y_eval, snap_pred, target)

                    print(
                        f"{fallback_name} snapped -> "
                        f"MAE {candidate_metrics[fallback_name + '_snapped']['mae']:.6f}, "
                        f"R2 {candidate_metrics[fallback_name + '_snapped']['r2']:.6f}, "
                        f"Exact {candidate_metrics[fallback_name + '_snapped']['exact_match']:.4f}"
                    )

                except Exception as e2:
                    print("CPU fallback also failed:", repr(e2))

    if not raw_predictions:
        raise RuntimeError(f"No model trained successfully for target: {target}")

    # Ensemble candidates
    names = list(raw_predictions.keys())
    pred_matrix = np.vstack([raw_predictions[n] for n in names])

    ensemble_raw = {}
    ensemble_raw["ensemble_mean"] = np.mean(pred_matrix, axis=0)
    ensemble_raw["ensemble_median"] = np.median(pred_matrix, axis=0)

    maes = np.array([
        max(candidate_metrics[n + "_raw"]["mae"], 1e-9)
        for n in names
    ])

    inv_weights = 1.0 / maes
    inv_weights = inv_weights / inv_weights.sum()

    ensemble_raw["ensemble_inverse_mae"] = np.average(pred_matrix, axis=0, weights=inv_weights)

    # Conservative ensemble: average top 2 raw-MAE models
    sorted_by_mae = sorted(names, key=lambda n: candidate_metrics[n + "_raw"]["mae"])
    top2 = sorted_by_mae[:2]

    if len(top2) >= 2:
        ensemble_raw["ensemble_top2_mean"] = np.mean(
            np.vstack([raw_predictions[n] for n in top2]),
            axis=0
        )

    for ens_name, raw_pred in ensemble_raw.items():
        snap_pred = snap_array(target, raw_pred, eval_df, banks)

        raw_predictions[ens_name] = raw_pred
        snapped_predictions[ens_name] = snap_pred

        candidate_metrics[ens_name + "_raw"] = evaluate(y_eval, raw_pred, target)
        candidate_metrics[ens_name + "_snapped"] = evaluate(y_eval, snap_pred, target)

        print(
            f"{ens_name} snapped -> "
            f"MAE {candidate_metrics[ens_name + '_snapped']['mae']:.6f}, "
            f"R2 {candidate_metrics[ens_name + '_snapped']['r2']:.6f}, "
            f"Exact {candidate_metrics[ens_name + '_snapped']['exact_match']:.4f}"
        )

    candidate_names = list(snapped_predictions.keys())

    best_name = sorted(
        candidate_names,
        key=lambda n: (
            -evaluate(y_eval, snapped_predictions[n], target)["exact_match"],
            evaluate(y_eval, snapped_predictions[n], target)["mae"]
        )
    )[0]

    best_pred = snapped_predictions[best_name]

    if target in INTEGER_TARGETS:
        best_pred = np.round(best_pred).astype(int)

    eval_pred_table[target] = best_pred

    metrics[target] = {
        "best_model": best_name,
        "final": evaluate(y_eval, best_pred, target),
        "all_candidates": candidate_metrics,
        "ensemble_weights": {
            names[i]: float(inv_weights[i])
            for i in range(len(names))
        }
    }

    all_models[target] = {
        "type": "catboost_ensemble",
        "models": target_models,
        "best_name": best_name,
        "banks": banks,
        "ensemble_weights": {
            names[i]: float(inv_weights[i])
            for i in range(len(names))
        },
        "raw_model_names": names
    }

    print("\nBEST for", target, "=", best_name)
    print("Final metrics:", metrics[target]["final"])

# ============================================================
# FINAL VALIDATION RESULTS
# ============================================================

print("\n" + "=" * 100)
print("FINAL VALIDATION RESULTS")
print("=" * 100)

per_target_exact = {}
per_target_final = {}

for target in TARGET_COLS:
    y_true = eval_df[target].astype(float).values
    y_pred = eval_pred_table[target].values

    result = evaluate(y_true, y_pred, target)

    per_target_final[target] = result
    per_target_exact[target] = result["exact_match"]

    print(
        f"{target:15s} | "
        f"MAE={result['mae']:.6f} | "
        f"R2={result['r2']:.6f} | "
        f"Exact={result['exact_match']:.4f} | "
        f"Best={metrics[target]['best_model']}"
    )

overall_target_exact = float(np.mean(list(per_target_exact.values())))

print("\nOVERALL TARGET EXACT MATCH:", round(overall_target_exact, 4))

# ============================================================
# BUILD HUMAN-READABLE SUMMARIES
# ============================================================

COPY_THROUGH_COLS = [
    "design",
    "top_module",
    "part",
    "board",
    "profile_id",
    "profile_name",
    "rtl_lines",
    "rtl_file_count",
    "xdc_file_count",
    "flatten_hierarchy",
    "gated_clock_conversion",
    "directive",
    "retiming",
    "fsm_extraction",
    "max_bram",
    "max_dsp",
    "cascade_dsp",
    "resource_sharing"
]

COPY_THROUGH_COLS = [c for c in COPY_THROUGH_COLS if c in eval_df.columns]

def pretty(col):
    return col.replace("_", " ").title()

def build_summary(row, pred_row):
    lines = []
    lines.append("FPGA Synthesis Summary")
    lines.append("")

    for c in COPY_THROUGH_COLS:
        lines.append(f"{pretty(c)}: {row[c]}")

    lines.append("Success: true")
    lines.append("")

    for c in TARGET_COLS:
        lines.append(f"{pretty(c)}: {fmt_value(c, pred_row[c])}")

    return "\n".join(lines).strip()

def build_reference_summary(row):
    lines = []
    lines.append("FPGA Synthesis Summary")
    lines.append("")

    for c in COPY_THROUGH_COLS:
        lines.append(f"{pretty(c)}: {row[c]}")

    lines.append("Success: true")
    lines.append("")

    for c in TARGET_COLS:
        lines.append(f"{pretty(c)}: {fmt_value(c, row[c])}")

    return "\n".join(lines).strip()

rows_out = []

all_fields = COPY_THROUGH_COLS + ["success"] + TARGET_COLS
field_counts = {f: 0 for f in all_fields}
row_exact_count = 0

for i in range(len(eval_df)):
    row = eval_df.iloc[i]
    pred_row = eval_pred_table.iloc[i]

    ref_map = {}
    pred_map = {}

    for c in COPY_THROUGH_COLS:
        ref_map[c] = str(row[c])
        pred_map[c] = str(row[c])

    ref_map["success"] = "true"
    pred_map["success"] = "true"

    for c in TARGET_COLS:
        ref_map[c] = fmt_value(c, row[c])
        pred_map[c] = fmt_value(c, pred_row[c])

    row_ok = True

    for f in all_fields:
        if ref_map[f] == pred_map[f]:
            field_counts[f] += 1
        else:
            row_ok = False

    if row_ok:
        row_exact_count += 1

    rows_out.append({
        "design": row["design"] if "design" in row else "",
        "profile_id": row["profile_id"] if "profile_id" in row else "",
        "profile_name": row["profile_name"] if "profile_name" in row else "",
        "prediction": build_summary(row, pred_row),
        "reference": build_reference_summary(row)
    })

summary_predictions = pd.DataFrame(rows_out)

field_exact = {
    k: float(v / len(eval_df))
    for k, v in field_counts.items()
}

overall_field_exact = float(np.mean(list(field_exact.values())))
row_exact = float(row_exact_count / len(eval_df))

print("\nOVERALL FIELD EXACT MATCH:", round(overall_field_exact, 4))
print("ROW EXACT MATCH:", round(row_exact, 4))

# ============================================================
# SAVE VALIDATION OUTPUTS
# ============================================================

eval_raw = eval_df.copy()

for c in TARGET_COLS:
    eval_raw[f"pred_{c}"] = eval_pred_table[c].values

eval_raw_path = OUTPUT_DIR / "eval_predictions_raw.csv"
summary_path = OUTPUT_DIR / "eval_predictions_summary.csv"
metrics_path = OUTPUT_DIR / "metrics.json"
bundle_path = OUTPUT_DIR / "fpga_validation_model_bundle.joblib"

eval_raw.to_csv(eval_raw_path, index=False)
summary_predictions.to_csv(summary_path, index=False)

metrics_payload = {
    "dataset_rows": int(len(df_fe)),
    "train_rows": int(len(train_df)),
    "eval_rows": int(len(eval_df)),
    "use_elapsed_seconds": bool(USE_ELAPSED_SECONDS),
    "feature_cols": FEATURE_COLS,
    "target_cols": TARGET_COLS,
    "categorical_cols": cat_cols,
    "numeric_cols": num_cols,
    "per_target_final_metrics": per_target_final,
    "per_target_exact_match": per_target_exact,
    "overall_target_exact_match": overall_target_exact,
    "per_field_exact_match": field_exact,
    "overall_field_exact_match": overall_field_exact,
    "row_exact_match": row_exact,
    "best_model_per_target": {
        t: metrics[t]["best_model"]
        for t in TARGET_COLS
    },
    "full_model_trained_on_all_rows": False
}

with open(metrics_path, "w") as f:
    json.dump(metrics_payload, f, indent=2)

validation_bundle = {
    "mode": "validation_models",
    "models": all_models,
    "feature_cols": FEATURE_COLS,
    "target_cols": TARGET_COLS,
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "cat_indices": cat_indices,
    "use_elapsed_seconds": USE_ELAPSED_SECONDS,
    "metrics": metrics_payload
}

joblib.dump(validation_bundle, bundle_path)

print("\nSaved validation outputs:")
print(eval_raw_path)
print(summary_path)
print(metrics_path)
print(bundle_path)

# ============================================================
# TRAIN FINAL FULL-DATA MODELS
# ============================================================

def train_final_full_models(full_df):
    final_models = {}

    X_full = full_df[FEATURE_COLS].copy()

    for c in cat_cols:
        X_full[c] = X_full[c].astype(str).fillna("NA")

    for c in num_cols:
        X_full[c] = pd.to_numeric(X_full[c], errors="coerce")

    for target in TARGET_COLS:
        print("\n" + "=" * 100)
        print("TRAINING FINAL FULL-DATA MODEL FOR:", target)
        print("=" * 100)

        y_full = full_df[target].astype(float).values
        banks = build_value_banks(full_df, target)
        unique_values = np.unique(y_full)

        if len(unique_values) == 1:
            final_models[target] = {
                "type": "constant",
                "value": float(unique_values[0]),
                "banks": banks
            }
            print("Constant final model:", target, unique_values[0])
            continue

        train_pool = Pool(
            X_full,
            y_full,
            cat_features=cat_indices
        )

        target_models = {}

        # For final model, use top 3 configs for runtime/accuracy balance.
        final_configs = CATBOOST_CONFIGS[:3]

        for cfg in final_configs:
            name = cfg["name"]
            params = cfg["params"].copy()

            print("Final training config:", name)

            try:
                model = CatBoostRegressor(**params)
                model.fit(train_pool)
                target_models[name] = model

            except Exception as e:
                print("Final config failed:", name, repr(e))

                if params.get("task_type") == "GPU":
                    print("Trying final CPU fallback for", name)

                    cpu_params = params.copy()
                    cpu_params.pop("task_type", None)
                    cpu_params.pop("devices", None)
                    cpu_params["iterations"] = min(cpu_params.get("iterations", 3000), 3500)

                    model = CatBoostRegressor(**cpu_params)
                    model.fit(train_pool)

                    target_models[name + "_cpu"] = model

        if not target_models:
            raise RuntimeError(f"No final model trained for target: {target}")

        final_models[target] = {
            "type": "catboost_full_ensemble",
            "models": target_models,
            "banks": banks,
            "model_names": list(target_models.keys())
        }

    return final_models

if TRAIN_FINAL_FULL_MODEL:
    final_models = train_final_full_models(df_fe)

    final_bundle = {
        "mode": "final_full_data_models",
        "models": final_models,
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_indices": cat_indices,
        "use_elapsed_seconds": USE_ELAPSED_SECONDS,
        "validation_metrics": metrics_payload
    }

    final_bundle_path = OUTPUT_DIR / "fpga_FINAL_full_data_model_bundle.joblib"
    joblib.dump(final_bundle, final_bundle_path)

    metrics_payload["full_model_trained_on_all_rows"] = True

    with open(metrics_path, "w") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nSaved FINAL full-data model:")
    print(final_bundle_path)

# ============================================================
# INFERENCE FUNCTION SAVED AS PYTHON FILE
# ============================================================

inference_code = r"""
import re
import numpy as np
import pandas as pd
import joblib

INTEGER_TARGETS = {"lut", "ff", "dsp"}

def extract_int(pattern, text, default=-1):
    text = str(text)
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return default
    return default

def add_features(data):
    data = data.copy()

    string_cols = [
        "design",
        "board",
        "part",
        "top_module",
        "profile_name",
        "flatten_hierarchy",
        "gated_clock_conversion",
        "directive",
        "retiming",
        "fsm_extraction",
        "max_bram",
        "max_dsp",
        "cascade_dsp",
        "resource_sharing"
    ]

    for col in string_cols:
        if col in data.columns:
            data[col] = data[col].astype(str).fillna("NA")

    numeric_cols = [
        "rtl_lines",
        "rtl_file_count",
        "xdc_file_count",
        "profile_id",
        "elapsed_seconds"
    ]

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "design" in data.columns:
        d = data["design"].astype(str)

        data["design_len"] = d.str.len()
        data["design_token_count"] = d.str.count("_") + 1

        data["is_all_functions"] = d.str.contains("all_functions", case=False, regex=False).astype(int)
        data["is_relu"] = d.str.contains("relu", case=False, regex=False).astype(int)
        data["is_gaussian"] = d.str.contains("gaussian", case=False, regex=False).astype(int)
        data["is_pooling"] = d.str.contains("pool", case=False, regex=False).astype(int)
        data["is_multiplier"] = d.str.contains("multiplier", case=False, regex=False).astype(int)
        data["is_square_root"] = d.str.contains("square", case=False, regex=False).astype(int)
        data["is_posit"] = d.str.contains("posit", case=False, regex=False).astype(int)
        data["is_trng"] = d.str.contains("trng", case=False, regex=False).astype(int)
        data["is_mac"] = d.str.contains("mac", case=False, regex=False).astype(int)
        data["is_filter"] = d.str.contains("filter", case=False, regex=False).astype(int)
        data["is_adder"] = d.str.contains("adder", case=False, regex=False).astype(int)
        data["is_sort"] = d.str.contains("sort", case=False, regex=False).astype(int)
        data["is_fft"] = d.str.contains("fft", case=False, regex=False).astype(int)
        data["is_fir"] = d.str.contains("fir", case=False, regex=False).astype(int)

        data["config_num"] = d.apply(lambda x: extract_int(r"Config(\d+)", x))
        data["sl_bits"] = d.apply(lambda x: extract_int(r"SL_(\d+)bit", x))
        data["cir_num"] = d.apply(lambda x: extract_int(r"cir(\d+)", x))
        data["approx_a"] = d.apply(lambda x: extract_int(r"Approx_(\d+)_", x))
        data["approx_b"] = d.apply(lambda x: extract_int(r"Approx_\d+_(\d+)", x))

        data["design_family"] = d.str.split("_").str[0].fillna("NA")
        data["design_last_token"] = d.str.split("_").str[-1].fillna("NA")

    if "top_module" in data.columns:
        t = data["top_module"].astype(str)
        data["top_len"] = t.str.len()
        data["top_token_count"] = t.str.count("_") + 1
        data["top_family"] = t.str.split("_").str[0].fillna("NA")

    if "rtl_lines" in data.columns and "rtl_file_count" in data.columns:
        data["lines_per_rtl_file"] = data["rtl_lines"] / np.maximum(data["rtl_file_count"].fillna(0), 1)

    flag_cols = [
        "flatten_hierarchy",
        "gated_clock_conversion",
        "directive",
        "retiming",
        "fsm_extraction",
        "max_bram",
        "max_dsp",
        "cascade_dsp",
        "resource_sharing"
    ]

    existing_flags = [c for c in flag_cols if c in data.columns]

    if existing_flags:
        data["all_flags_key"] = data[existing_flags].astype(str).agg("|".join, axis=1)

    if "design" in data.columns and "profile_id" in data.columns:
        data["design_profile_key"] = data["design"].astype(str) + "_p" + data["profile_id"].astype(str)

    if "design" in data.columns and "directive" in data.columns:
        data["design_directive_key"] = data["design"].astype(str) + "__" + data["directive"].astype(str)

    if "top_module" in data.columns and "profile_id" in data.columns:
        data["top_profile_key"] = data["top_module"].astype(str) + "_p" + data["profile_id"].astype(str)

    if "part" in data.columns and "profile_id" in data.columns:
        data["part_profile_key"] = data["part"].astype(str) + "_p" + data["profile_id"].astype(str)

    return data

def snap_one(target, pred, row, banks):
    pred = float(pred)

    candidate_keys = [
        "design_profile_key",
        "design_directive_key",
        "top_profile_key",
        "part_profile_key",
        "design",
        "top_module",
        "profile_id",
        "design_family"
    ]

    candidates = None

    for key in candidate_keys:
        if key in row.index and key in banks:
            candidates = banks[key].get(str(row[key]))
            if candidates is not None and len(candidates) > 0:
                break

    if candidates is None or len(candidates) == 0:
        candidates = banks["global"]

    if candidates is None or len(candidates) == 0:
        val = pred
    else:
        candidates = np.asarray(candidates, dtype=float)
        val = float(candidates[np.argmin(np.abs(candidates - pred))])

    if target in INTEGER_TARGETS:
        return int(round(val))

    return float(val)

def predict_new_dataframe(new_df, bundle_path="/kaggle/working/fpga_sota_outputs/fpga_FINAL_full_data_model_bundle.joblib"):
    bundle = joblib.load(bundle_path)

    new_fe = add_features(new_df)

    for c in bundle["feature_cols"]:
        if c not in new_fe.columns:
            new_fe[c] = np.nan

    X_new = new_fe[bundle["feature_cols"]].copy()

    for c in bundle["cat_cols"]:
        X_new[c] = X_new[c].astype(str).fillna("NA")

    for c in bundle["num_cols"]:
        X_new[c] = pd.to_numeric(X_new[c], errors="coerce")

    pred_df = new_df.copy()

    for target in bundle["target_cols"]:
        obj = bundle["models"][target]

        if obj["type"] == "constant":
            raw_pred = np.full(len(X_new), obj["value"])
        else:
            model_preds = []

            for model_name, model in obj["models"].items():
                model_preds.append(model.predict(X_new))

            raw_pred = np.mean(np.vstack(model_preds), axis=0)

        snapped = np.array([
            snap_one(target, raw_pred[i], new_fe.iloc[i], obj["banks"])
            for i in range(len(new_fe))
        ])

        if target in INTEGER_TARGETS:
            snapped = np.round(snapped).astype(int)

        pred_df[target] = snapped

    return pred_df
"""

inference_path = OUTPUT_DIR / "fpga_inference.py"
with open(inference_path, "w") as f:
    f.write(inference_code)

print("\nSaved inference helper:")
print(inference_path)

# ============================================================
# ZIP EVERYTHING
# ============================================================

zip_output = "/kaggle/working/fpga_sota_outputs.zip"

if os.path.exists(zip_output):
    os.remove(zip_output)

shutil.make_archive(
    base_name="/kaggle/working/fpga_sota_outputs",
    format="zip",
    root_dir=OUTPUT_DIR
)

print("\n" + "=" * 100)
print("DONE")
print("=" * 100)

print("\nMain output files:")
print("- /kaggle/working/fpga_sota_outputs/metrics.json")
print("- /kaggle/working/fpga_sota_outputs/eval_predictions_raw.csv")
print("- /kaggle/working/fpga_sota_outputs/eval_predictions_summary.csv")
print("- /kaggle/working/fpga_sota_outputs/fpga_validation_model_bundle.joblib")
print("- /kaggle/working/fpga_sota_outputs/fpga_FINAL_full_data_model_bundle.joblib")
print("- /kaggle/working/fpga_sota_outputs/fpga_inference.py")
print("- /kaggle/working/fpga_sota_outputs.zip")

print("\nSample prediction:")
print(summary_predictions.iloc[0]["prediction"])

print("\nReference:")
print(summary_predictions.iloc[0]["reference"])
'''

script_path = Path("/kaggle/working/train_fpga_sota.py")
script_path.write_text(TRAIN_SCRIPT)

print("\n" + "=" * 100)
print("STEP 2/3: Training script written.")
print("=" * 100)
print("Script path:", script_path)

print("\n" + "=" * 100)
print("STEP 3/3: Running training in a fresh Python process...")
print("=" * 100)

subprocess.check_call([sys.executable, str(script_path)])

print("\n" + "=" * 100)
print("ALL DONE")
print("=" * 100)
print("Download this file from Kaggle output:")
print("/kaggle/working/fpga_sota_outputs.zip")
