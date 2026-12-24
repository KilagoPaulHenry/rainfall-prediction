# Next-Day Rainfall Prediction with Machine Learning

Predict whether rain will occur tomorrow from daily weather observations using decision trees and random forests, with hyperparameter tuning and feature importance.

## Objective

RainTomorrow: 0 = no rain, 1 = rain.

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, JupyterLab, joblib.

## Repository structure

```text
rainfall-prediction/
├── README.md
├── rainfall_prediction.ipynb
├── train.py
├── requirements.txt
├── .gitignore
├── data/README.md
├── notebooks/original_experiment.ipynb
└── results/
    ├── README.md
    └── original_metrics.csv
```

## Historical experiment results

| Model | Test accuracy |
|---|---:|
| Decision tree | 72.23% |
| Random forest | 80.06% |
| Tuned random forest | 80.782% |

The notebook displayed 99,516 labeled raw rows and 42,677 unlabeled rows. After its preprocessing, 75,534 labeled rows remained, with a 70/30 split. The original tuned forest confusion matrix was TN=16,899, FP=668, FN=3,687, TP=1,407; rain recall was only about 27.62%. Its grid search used the full labeled dataset before the final split, imputation/scaling occurred before splitting, unknown data was scaled independently, and resetting indices before concatenating could misalign records. The revised script keeps rows aligned and fits all preprocessing and tuning only on training data, uses consistent encodings on unknown data, includes a majority baseline, and reports rain recall and average precision. The two original test splits are not identical, so their scores are not strictly comparable. Original scores are historical and not independently verified.

## Installation and use

Open a terminal in the extracted repository folder, then run:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See [dataset instructions](data/README.md). The CSV files are not included. Once the dataset is in place:

```bash
python train.py
```

Alternatively, launch `jupyter lab` and open `rainfall_prediction.ipynb` from the repository root.

## Outputs and next steps

To predict on the original unlabeled CSV:

```bash
python train.py --unknown data/Assignment3-UnknownData.csv
```

Outputs include classification reports, confusion matrices, a fitted model, feature importance, tuned parameters, and optional predictions. For operational forecasting, use chronological and location-aware validation if the underlying dates and stations are available; only use observations known by the intended forecast time.

The revised pipeline is a new implementation; its results must be generated using the original data. No production performance or dataset license is claimed. Only load joblib files from trusted sources. The archived notebook is provided for transparency, not as the recommended runnable workflow.
