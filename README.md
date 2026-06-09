# QoRNet

**QoRNet** is an RTL-centric machine learning framework for predicting post-implementation FPGA quality of results (QoR) from RTL metadata and AMD Vivado synthesis-option profiles.

The project accompanies the paper **"QoRNet: A RTL-Centric Framework for Efficient FPGA Quality-of-Results Prediction"** and provides a reproducible Kaggle-oriented training pipeline for resource, timing, and power prediction on the [FPGA Reports V2 Kaggle dataset](https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2).

## Why QoRNet?

FPGA implementation is expensive to iterate. Designers often need to evaluate many combinations of synthesis options before learning their effects on LUTs, FFs, timing, frequency, and power. QoRNet learns those implementation outcomes directly from existing RTL metadata and synthesis-option descriptors, reducing the need for repeated full place-and-route runs during early design-space exploration.

## Key Ideas

- Predicts post-implementation QoR from RTL metadata and Vivado synthesis settings.
- Uses target-specific CatBoost regressors for mixed categorical and numeric EDA features.
- Builds feature interactions across design, top module, FPGA part, profile, directive, and synthesis-option fields.
- Applies legal-value snapping so regression outputs match values that can appear in implementation reports.
- Produces validation metrics, raw predictions, report-style summaries, model bundles, and an inference helper.

## Repository Layout

```text
QoRNet/
|-- README.md
|-- train.py
`-- Predicting_FPGA_Post_Implementation_Quality_from_RTL_Metadata_and_Vivado_Synthesis_Options.pdf
```

## Paper Artifact

The included paper reports QoRNet on the [FPGA Reports V2 dataset](https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2), a labeled FPGA implementation corpus with:

| Item | Value |
| --- | ---: |
| Complete labeled records | 1,152 |
| RTL designs | 48 |
| Synthesis profiles per design | 24 |
| Target FPGA | Xilinx Artix-7 xc7a100tcsg324-1 |
| Feature columns | 50 |
| Categorical / numeric features | 23 / 27 |
| QoR targets | 10 |
| Train / validation rows | 1,056 / 96 |
| Validation strategy | Design-stratified 90/10 split |
| Elapsed time used as feature | No |

## QoR Targets

QoRNet predicts the following post-implementation metrics when they are present in the dataset:

| Category | Targets |
| --- | --- |
| Resources | `lut`, `ff`, `bram`, `dsp` |
| Timing | `worst_slack`, `total_slack`, `fmax` |
| Power | `power`, `dynamic_power`, `static_power` |

## Reported Validation Results

The paper reports the following results on 96 held-out implementation records:

| Target | Selected predictor | MAE | R2 | Exact match |
| --- | --- | ---: | ---: | ---: |
| LUT | CatBoost depth7, lr 0.03 | 1.9375 | 0.9987 | 84.38% |
| FF | CatBoost depth8, lr 0.025 | 0.9167 | 0.9964 | 97.92% |
| BRAM | Constant | 0.0000 | 0.0000 | 100.00% |
| DSP | CatBoost depth8, lr 0.025 | 0.0000 | 1.0000 | 100.00% |
| Worst slack | Top-2 ensemble mean | 0.0271 | 0.9966 | 87.50% |
| Total slack | CatBoost depth6, lr 0.035 | 0.0313 | 0.9975 | 98.96% |
| Fmax | Top-2 ensemble mean | 2.2048 | 0.9772 | 87.50% |
| Power | CatBoost depth6, lr 0.035 | 0.0049 | 0.9935 | 88.54% |
| Dynamic power | Constant | 0.0000 | 0.0000 | 100.00% |
| Static power | CatBoost depth8, lr 0.025 | 0.000031 | 0.999997 | 96.88% |

Summary metrics reported in the paper:

| Metric | Value |
| --- | ---: |
| Average target exact match | 94.17% |
| Average field exact match | 97.99% |
| Full-row exact reconstruction | 77.08% |

## Method Overview

1. **Dataset discovery**
   The training script searches for `fpga_ml_dataset.csv` from the [FPGA Reports V2 Kaggle dataset](https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2) under `/kaggle/input`, `/kaggle/working`, and `/mnt/data`. It can also extract the CSV from a zip archive in those locations.

2. **Cleaning**
   Failed implementation rows are removed when a `success` column is available. Target columns are converted to numeric values and incomplete target rows are dropped.

3. **Feature engineering**
   QoRNet combines raw metadata, Vivado option values, design-name tokens, design-family indicators, top-module descriptors, and interaction keys such as design-profile and design-directive pairs.

4. **Target-wise modeling**
   Each QoR target is modeled separately using multiple CatBoost configurations. The script evaluates raw predictors and ensemble candidates per target.

5. **Legal-value snapping**
   Raw predictions are snapped to the nearest context-specific value bank selected by design-profile, design-directive, top-profile, part-profile, design, top module, profile id, design family, and a global fallback.

6. **Final model training**
   After validation, the script trains final full-data models and exports reusable inference artifacts.

## Quick Start

The current training script is designed as a one-stop Kaggle cell/script. It repairs the Kaggle Python environment, writes the full training program to `/kaggle/working/train_fpga_sota.py`, runs it in a fresh Python process, and packages the outputs.

### 1. Prepare the dataset

Attach the [FPGA Reports V2 Kaggle dataset](https://www.kaggle.com/datasets/aryamanpathak/fpga-reports-v2) to the Kaggle notebook, or place `fpga_ml_dataset.csv` in a Kaggle input dataset or working directory. The expected dataset contains RTL metadata, synthesis-option columns, and one or more QoR target columns listed above.

### 2. Run training

```bash
python train.py
```

The script installs the pinned runtime stack used by the artifact:

```text
numpy==1.26.4
scipy==1.14.1
pandas==2.2.2
catboost==1.2.7
joblib==1.4.2
```

### 3. Download outputs

After training, the main artifact is:

```text
/kaggle/working/fpga_sota_outputs.zip
```

The zip contains:

| Output | Description |
| --- | --- |
| `metrics.json` | Validation metrics, feature schema, target schema, and selected models |
| `eval_predictions_raw.csv` | Held-out rows with predicted target columns |
| `eval_predictions_summary.csv` | Report-style prediction/reference summaries |
| `fpga_validation_model_bundle.joblib` | Validation model bundle |
| `fpga_FINAL_full_data_model_bundle.joblib` | Final model bundle trained on all rows |
| `fpga_inference.py` | Helper for loading a model bundle and predicting new rows |

## Inference

After training, use the exported helper inside the output bundle:

```python
import pandas as pd
from fpga_inference import predict_new_dataframe

new_rows = pd.read_csv("new_fpga_profiles.csv")
predictions = predict_new_dataframe(
    new_rows,
    bundle_path="fpga_FINAL_full_data_model_bundle.joblib",
)

predictions.to_csv("qornet_predictions.csv", index=False)
```

Input rows should provide the same metadata and synthesis-option columns used during training. Missing model features are filled with `NaN`, while categorical columns are normalized to strings.

## Reproducibility Notes

- Random seeds are fixed to `42` for NumPy, Python, and the primary split routine.
- Validation uses a design-stratified 90/10 split, preserving representation for each RTL design.
- `elapsed_seconds` is excluded by default to avoid relying on runtime information as a predictive feature.
- GPU training is used when available; otherwise the script falls back to CPU-friendly CatBoost configurations.
- Generated model bundles and dataset files are intentionally ignored by git to keep the repository lightweight and review-friendly.

## Citation

If you use this artifact, please cite the accompanying paper:

```bibtex
@misc{qornet2026,
  title        = {QoRNet: A RTL-Centric Framework for Efficient FPGA Quality-of-Results Prediction},
  author       = {Biradar, Shreyas and Pathak, Aryaman and M, Arun and Sagiraju, Nipun and Rao, Madhav},
  year         = {2026},
  note         = {Artifact repository}
}
```

## Authors

- Shreyas Biradar, IIIT-Bangalore
- Aryaman Pathak, IIIT-Bangalore
- Arun M, IIIT-Bangalore
- Nipun Sagiraju, IIIT-Bangalore
- Madhav Rao, IIIT-Bangalore

## License

No license file is currently included. Add a license before public reuse beyond paper review or archival evaluation.
