# River Flood Prediction — VS Code / Python version

This project runs as regular Python scripts (`.py`) in Visual Studio Code. Jupyter Notebook is not required.

## Project structure

```text
Flood-Prediction-VSCode/
├── data/
│   └── flood_risk_dataset_india.csv
├── models/
│   └── flood_model.joblib       # generated after training
├── outputs/
│   ├── metrics.json             # generated after training
│   ├── classification_report.txt
│   └── confusion_matrix.png
├── train_model.py
├── predict.py
├── requirements.txt
└── README.md
```

## 1. Open the project

Extract the ZIP, then in VS Code choose **File → Open Folder** and select `Flood-Prediction-VSCode`.
Install the Microsoft **Python** extension if it is not already installed.

## 2. Create a virtual environment

In VS Code, open **Terminal → New Terminal** and run:

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`, or run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and use `.venv\Scripts\python.exe` for the commands below.

## 3. Train the model

```powershell
python train_model.py
```

The script trains a Random Forest **classifier** to predict `Flood Occurred` (0 = no flood, 1 = flood). It automatically encodes the categorical `Land Cover` and `Soil Type` columns, splits the dataset into training and test sets, and saves the full preprocessing/model pipeline to `models/flood_model.joblib`. Evaluation metrics and a confusion-matrix image are saved in `outputs/`.

## 4. Make a prediction

After training finishes, run:

```powershell
python predict.py
```

Enter values when prompted. Press Enter to accept the example value shown in brackets. The example values are only for demonstrating how the script works.

## Dataset and interpretation caveat

The supplied `flood_risk_dataset_india.csv` contains 10,000 rows and the target column `Flood Occurred`. The original repository README describes the dataset as synthetic. Therefore, test scores and example predictions are only an educational demonstration; they do not validate real-world flood forecasting. Do not use this model for emergency decisions. Reliable forecasting would require quality-controlled real hydrological observations, timestamps/sequences, independent geographic/temporal testing, and expert validation.

## What changed from the notebook repository?

- Replaced the notebook-only workflow with `train_model.py` and `predict.py`.
- Used a classification algorithm because `Flood Occurred` is a binary target (0/1). A regressor that predicts fractional values for this label is not the appropriate primary model.
- Put categorical encoding and the classifier in one scikit-learn pipeline so inference applies the same preprocessing as training.
- Kept the original dataset; no external API or Jupyter installation is required.
