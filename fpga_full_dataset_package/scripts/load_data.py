#!/usr/bin/env python3
"""load_data.py
Simple helpers to load the FPGA ML dataset into pandas / numpy.

Usage:
    from load_data import load_csv, load_json, get_feature_target_split

    df = load_csv()
    X, y = get_feature_target_split(df, target="lut")
"""
import json
import os
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    raise ImportError("pandas is required. Install with: pip install pandas")

ROOT = Path(__file__).parent.parent
CSV_PATH = ROOT / "data" / "fpga_ml_dataset.csv"
JSON_PATH = ROOT / "data" / "fpga_ml_dataset.json"
META_PATH = ROOT / "metadata" / "flag_profiles.json"


def load_csv() -> "pd.DataFrame":
    """Load dataset as a pandas DataFrame from CSV."""
    return pd.read_csv(CSV_PATH)


def load_json() -> list:
    """Load dataset as a list of dicts from JSON."""
    with open(JSON_PATH) as f:
        return json.load(f)


def load_flag_profiles() -> dict:
    """Load flag profile metadata."""
    with open(META_PATH) as f:
        return json.load(f)


def get_feature_target_split(
    df: "pd.DataFrame",
    target: str = "lut",
    drop_meta: bool = True,
    encode_flags: bool = True,
):
    """Split DataFrame into features X and target y.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset DataFrame.
    target : str
        Target column name. Common choices:
        - "lut", "ff", "bram", "dsp"        (resource usage)
        - "worst_slack", "fmax"             (timing)
        - "power", "dynamic_power"          (power)
    drop_meta : bool
        If True, drop non-predictive metadata columns
        (design, board, part, top_module, profile_id, profile_name, success, error_msg).
    encode_flags : bool
        If True, one-hot encode the 9 categorical flag columns.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    """
    y = df[target]
    X = df.copy()

    meta_cols = [
        "design", "board", "part", "top_module",
        "profile_id", "profile_name", "success", "error_msg",
    ]
    # Also drop the target from features
    if target in X.columns:
        X = X.drop(columns=[target])

    if drop_meta:
        X = X.drop(columns=[c for c in meta_cols if c in X.columns])

    if encode_flags:
        flag_cols = [
            "flatten_hierarchy", "gated_clock_conversion", "directive",
            "retiming", "fsm_extraction", "max_bram", "max_dsp",
            "cascade_dsp", "resource_sharing",
        ]
        X = pd.get_dummies(X, columns=[c for c in flag_cols if c in X.columns])

    return X, y


if __name__ == "__main__":
    df = load_csv()
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    print(f"\nSample split (target=lut):")
    X, y = get_feature_target_split(df, target="lut")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
