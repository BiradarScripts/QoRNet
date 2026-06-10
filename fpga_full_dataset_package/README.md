# FPGA ML Dataset — Synthesis Flags Expansion (FULL PACKAGE)

A complete dataset of **1,296** FPGA implementation runs (54 RTL designs × 24 Vivado synthesis flag profiles), including raw Vivado reports for every single run.

## Quick Stats
| Metric | Value |
|---|---|
| Total runs | **1,296** |
| Successful runs | **1,152** |
| Failed runs | 144 |
| Designs | 54 (48 successful, 6 failed) |
| Flag profiles | 24 |
| Target FPGA | Xilinx Artix-7 (xc7a100tcsg324-1) |
| Tool | Vivado 2023.1 |

## Package Contents

```
fpga_full_dataset_package/
├── data/                              # ML-ready clean dataset
│   ├── fpga_ml_dataset.csv            # 1,152 rows × 30 columns (successful only)
│   └── fpga_ml_dataset.json           # Same data as JSON list
├── raw_reports/                       # FULL raw Vivado reports (1,296 runs)
│   ├── <design>_p<profile_id>/
│   │   ├── flags.json                 # Exact flags used for this run
│   │   └── reports/
│   │       ├── utilization.rpt        # Vivado utilization report
│   │       ├── timing.rpt             # Vivado timing report
│   │       └── power.rpt              # Vivado power report
│   └── ... (1,296 directories total)
├── metadata/
│   ├── designs.txt                    # List of 48 successful design names
│   ├── flag_profiles.json             # Mapping of profile_id → flag settings
│   ├── stats.json                     # Dataset statistics
│   └── run_index.json                 # Master index: run_name → report paths
├── scripts/
│   └── load_data.py                   # Pandas helper + feature/target splitter
└── README.md                          # This file
```

## ML-Ready Dataset (`data/`)

### Column Descriptions

#### Metadata / Design Info
| Column | Description |
|---|---|
| `design` | RTL design name |
| `board` | Target board family (artix7) |
| `part` | FPGA part number |
| `top_module` | Top-level module name |
| `rtl_lines` | Total lines of RTL code |
| `rtl_file_count` | Number of RTL source files |
| `xdc_file_count` | Number of XDC constraint files |
| `profile_id` | Integer ID of flag profile (1–24) |
| `profile_name` | Human-readable profile name |
| `elapsed_seconds` | Vivado runtime for this run |

#### Synthesis / Implementation Flags (9 categorical features)
These are the **independent variables** you can tune to predict metrics.

| Column | Possible Values |
|---|---|
| `flatten_hierarchy` | default, full, rebuilt, none |
| `gated_clock_conversion` | default, off, on |
| `directive` | default, AreaOptimized_high, AreaOptimized_medium, PerformanceOptimized, RuntimeOptimized, AlternateRoutability |
| `retiming` | default, on |
| `fsm_extraction` | default, off, one_hot, sequential |
| `max_bram` | default, 0, -1, 10 |
| `max_dsp` | default, 0, -1, 10 |
| `cascade_dsp` | default, tree, auto, force |
| `resource_sharing` | default, off, on, auto |

#### Target Metrics (dependent variables)

| Column | Unit | Description |
|---|---|---|
| `lut` | count | Look-Up Tables used |
| `ff` | count | Flip-Flops used |
| `bram` | count | Block RAMs used |
| `dsp` | count | DSP slices used |
| `worst_slack` | ns | Worst Negative Slack (setup) |
| `total_slack` | ns | Total Negative Slack |
| `fmax` | MHz | Maximum achievable clock frequency |
| `power` | W | Total on-chip power |
| `dynamic_power` | W | Dynamic power |
| `static_power` | W | Static power |

## Raw Reports (`raw_reports/`)

Every single run has its complete Vivado reports preserved:
- `utilization.rpt` — Full resource utilization breakdown (LUTs by type, FF, BRAM, DSP, carry, etc.)
- `timing.rpt` — Full timing analysis (setup/hold slack, path details, clock domains)
- `power.rpt` — Full power analysis (dynamic, static, by resource type)
- `flags.json` — The exact 9 flags used for that specific run

**Total raw report files**: ~5,000 files across 1,296 runs

### Using the Master Index
The `metadata/run_index.json` file maps every run to its report files:
```json
{
  "All_functions_Omkar_p1": {
    "run_name": "All_functions_Omkar_p1",
    "flags_json": "raw_reports/All_functions_Omkar_p1/flags.json",
    "reports": {
      "power.rpt": "raw_reports/All_functions_Omkar_p1/reports/power.rpt",
      "timing.rpt": "raw_reports/All_functions_Omkar_p1/reports/timing.rpt",
      "utilization.rpt": "raw_reports/All_functions_Omkar_p1/reports/utilization.rpt"
    }
  }
}
```

## Quick Start

### Load with pandas
```python
import pandas as pd

df = pd.read_csv("data/fpga_ml_dataset.csv")
print(df.shape)  # (1152, 30)
```

### Use the provided helper
```python
from scripts.load_data import load_csv, get_feature_target_split

df = load_csv()

# Predict LUT usage from RTL features + flags
X, y = get_feature_target_split(df, target="lut", encode_flags=True)
print(X.shape, y.shape)
```

### Access raw reports for a specific run
```python
import json

with open("metadata/run_index.json") as f:
    index = json.load(f)

# Get reports for a specific run
run = index["All_functions_Omkar_p1"]
with open(run["reports"]["timing.rpt"]) as f:
    timing_report = f.read()
print(timing_report[:1000])  # First 1000 chars
```

### Example: Train a simple model
```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred))
```

## Suggested ML Tasks

1. **Regression** — Predict `lut`, `ff`, `bram`, `dsp`, `worst_slack`, `fmax`, or `power` given RTL features + flags.
2. **Multi-task regression** — Predict all resource + timing metrics simultaneously.
3. **Flag recommendation** — Given an RTL design, recommend the best flag profile to optimize a target metric (e.g., minimize LUT or maximize FMax).
4. **Pareto frontier discovery** — Find flag configurations that achieve optimal trade-offs between area, timing, and power.
5. **Report text mining** — Extract additional features from the raw `.rpt` files (e.g., routing congestion, clock skew, specific cell types).

## Designs with High Flag Sensitivity (good for training)

| Design | LUT Range | WNS Range | FMax Range |
|---|---|---|---|
| CORDIC_Mahati_Vinay | 696 | — | — |
| Square-rooter_Prashanth | 689 | 5.85 ns | 28.3 MHz |
| CORDIC_sadrasabouri | 540 | 1.06 ns | 12.3 MHz |
| POSIT_Arun | 138 | 0.62 ns | 6.3 MHz |
| ECC_Processor_Pruthvi | 129 | 1.63 ns | 60.2 MHz |

## Excluded Designs (all 24 profiles failed)
The following 6 designs are excluded from the clean dataset because they consistently hit place_design DRC errors across all flag profiles. Their raw reports (with error logs) ARE included in `raw_reports/`:
- `ECDSA_Pruthvi`
- `FP_MultiPrecision_PE_novel`
- `FP_MultiPrecision_PE_novel_3modes`
- `Multipliers_Anshuman_Mahati`
- `Multipliers_taneroksuz`
- `SA_Kanish`

## Notes
- All runs include **full implementation**: `synth_design` → `opt_design` → `place_design` → `route_design` → `phys_opt_design -retime` (when retiming is on).
- The `success` column in the clean dataset is always `True` (failed runs filtered out).
- Failed runs are preserved in `raw_reports/` with their error information.
- `bram` and `dsp` may be `0` for designs that do not use those resources.
- Power values are reported by Vivado power analysis post-implementation.

## Citation
If you use this dataset, please reference the original work and note that this expanded version includes 24 Vivado synthesis flag permutations per design.
