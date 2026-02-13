# MLOps Assignment 1: Automation Using Makefile

## Overview

This project demonstrates an end-to-end machine learning pipeline for predicting Titanic survival using automated workflows controlled by GNU Make. The entire pipeline—from data downloading to model evaluation—is executed through a single Makefile, ensuring reproducibility and automation.

## Project Structure

```
ML-OPS-Assignment-1/
├── data/
│   ├── raw/                    # Raw downloaded dataset
│   └── processed/              # Preprocessed dataset
├── features/                   # Engineered features
├── models/                     # Trained models and test data
├── results/                    # Predictions and evaluation metrics
├── src/                        # Python source scripts
│   ├── download_data.py        # Dataset download script
│   ├── preprocess.py           # Data preprocessing script
│   ├── feature_engineering.py  # Feature engineering script
│   ├── train.py                # Model training script
│   ├── predict.py              # Prediction generation script
│   └── evaluate.py             # Model evaluation script
├── Makefile                    # Main automation controller
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Prerequisites

- Python 3.7 or higher
- GNU Make (for Windows, install via chocolatey or use Git Bash)
- Git (for version control)

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ML-OPS-Assignment-1
```

### 2. Install Dependencies

```bash
make setup
```

This command installs all required Python packages listed in `requirements.txt`:

- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- joblib

## Usage

### Run Complete Pipeline

To execute the entire machine learning pipeline with a single command:

```bash
make all
```

This will:

1. Install dependencies
2. Download the Titanic dataset
3. Preprocess the data
4. Engineer features
5. Train the model
6. Generate predictions
7. Evaluate model performance

### Run Individual Steps

You can also run individual pipeline stages:

```bash
# Download dataset
make download-data

# Preprocess data
make preprocess

# Engineer features
make features

# Train model
make train

# Generate predictions
make predict

# Evaluate model
make evaluate

# Clean generated files
make clean

# Show help
make help
```

## Pipeline Stages

### 1. Data Download (`download-data`)

- Downloads the Titanic dataset using seaborn
- Saves raw data to `data/raw/titanic.csv`
- **Output**: `data/raw/titanic.csv`

### 2. Preprocessing (`preprocess`)

- Handles missing values (age, embarked, fare)
- Encodes categorical variables (sex, embarked)
- Prepares data for feature engineering
- **Input**: `data/raw/titanic.csv`
- **Output**: `data/processed/titanic_processed.csv`

### 3. Feature Engineering (`features`)

- Creates new features:
  - `family_size`: Total family members (sibsp + parch + 1)
  - `is_alone`: Binary indicator for solo passengers
  - `fare_per_person`: Fare divided by family size
  - `age_group`: Age categorized into 5 groups
  - `fare_group`: Fare categorized into quartiles
- Scales continuous features using StandardScaler
- **Input**: `data/processed/titanic_processed.csv`
- **Output**: `features/titanic_features.csv`

### 4. Model Training (`train`)

- Trains Random Forest Classifier (default) or SVM
- Splits data into 80% train, 20% test
- Saves trained model and test data
- **Input**: `features/titanic_features.csv`
- **Output**:
  - `models/titanic_model.pkl`
  - `models/test_data.csv`
  - `models/feature_names.txt`

### 5. Prediction (`predict`)

- Generates predictions using trained model
- Calculates prediction probabilities
- **Input**:
  - `models/titanic_model.pkl`
  - `models/test_data.csv`
- **Output**:
  - `results/predictions.csv`
  - `results/prediction_summary.txt`

### 6. Evaluation (`evaluate`)

- Calculates performance metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - ROC AUC
- Generates confusion matrix
- Creates visualization plots
- **Input**: `results/predictions.csv`
- **Output**:
  - `results/evaluation_metrics.txt`
  - `results/confusion_matrix.png`
  - `results/roc_curve.png`

## Model Configuration

### Changing Model Type

By default, the pipeline uses Random Forest. To use SVM instead:

1. Edit the Makefile and change:

   ```makefile
   MODEL_TYPE := svm
   ```

2. Or run training directly:
   ```bash
   python src/train.py svm
   ```

### Model Hyperparameters

**Random Forest:**

- `n_estimators`: 100
- `max_depth`: 10
- `min_samples_split`: 5
- `min_samples_leaf`: 2

**SVM:**

- `kernel`: rbf
- `C`: 1.0
- `gamma`: scale

To modify hyperparameters, edit [src/train.py](src/train.py).

## Results

After running `make all`, you'll find:

1. **Predictions**: `results/predictions.csv`
   - Contains predictions, probabilities, and actual labels

2. **Evaluation Metrics**: `results/evaluation_metrics.txt`
   - Comprehensive performance metrics
   - Confusion matrix
   - Classification report

3. **Visualizations**:
   - `results/confusion_matrix.png`
   - `results/roc_curve.png`

## Cleaning Up

To remove all generated files and start fresh:

```bash
make clean
```

This removes:

- `data/raw/`
- `data/processed/`
- `features/`
- `models/`
- `results/`

## Dependencies

All Python dependencies are managed through `requirements.txt`:

```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
joblib==1.3.1
```

## Troubleshooting

### Make Command Not Found (Windows)

Install GNU Make using one of these methods:

- **Chocolatey**: `choco install make`
- **Git Bash**: Use the built-in make command
- **WSL**: Install Windows Subsystem for Linux

### Python Not Found

Ensure Python is installed and added to PATH:

```bash
python --version
```

### Module Import Errors

Reinstall dependencies:

```bash
make setup
```

or manually:

```bash
pip install -r requirements.txt
```

## Design Principles

1. **Modularity**: Each pipeline stage is a separate Python script
2. **Dependency Management**: Makefile tracks file dependencies
3. **Reproducibility**: Fixed random seeds and deterministic processing
4. **Automation**: No manual intervention required
5. **Error Handling**: Each script validates inputs and provides clear error messages

## Running Tests

To verify the complete pipeline works:

```bash
# Clean previous runs
make clean

# Run entire pipeline
make all

# Verify outputs
ls results/
```

Expected outputs:

- `results/predictions.csv`
- `results/prediction_summary.txt`
- `results/evaluation_metrics.txt`
- `results/confusion_matrix.png`
- `results/roc_curve.png`
