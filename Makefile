# Makefile for Titanic ML Pipeline
# This Makefile automates the entire machine learning workflow

# Python interpreter
PYTHON := python

# Directories
DATA_RAW := data/raw
DATA_PROCESSED := data/processed
FEATURES := features
MODELS := models
RESULTS := results
SRC := src

# Files
RAW_DATA := $(DATA_RAW)/titanic.csv
PROCESSED_DATA := $(DATA_PROCESSED)/titanic_processed.csv
FEATURE_DATA := $(FEATURES)/titanic_features.csv
MODEL := $(MODELS)/titanic_model.pkl
TEST_DATA := $(MODELS)/test_data.csv
PREDICTIONS := $(RESULTS)/predictions.csv
EVALUATION := $(RESULTS)/evaluation_metrics.txt

# Scripts
DOWNLOAD_SCRIPT := $(SRC)/download_data.py
PREPROCESS_SCRIPT := $(SRC)/preprocess.py
FEATURE_SCRIPT := $(SRC)/feature_engineering.py
TRAIN_SCRIPT := $(SRC)/train.py
PREDICT_SCRIPT := $(SRC)/predict.py
EVALUATE_SCRIPT := $(SRC)/evaluate.py

# Model type (can be 'random_forest' or 'svm')
MODEL_TYPE := random_forest

# Default target
.DEFAULT_GOAL := help

# Phony targets (targets that don't represent files)
.PHONY: help setup download-data preprocess features train predict evaluate all clean

# Help target - shows available commands
help:
	@echo "=========================================="
	@echo "Titanic ML Pipeline - Makefile Commands"
	@echo "=========================================="
	@echo ""
	@echo "Available targets:"
	@echo "  make help           - Show this help message"
	@echo "  make setup          - Install Python dependencies"
	@echo "  make download-data  - Download Titanic dataset"
	@echo "  make preprocess     - Preprocess the dataset"
	@echo "  make features       - Perform feature engineering"
	@echo "  make train          - Train the ML model"
	@echo "  make predict        - Generate predictions"
	@echo "  make evaluate       - Evaluate model performance"
	@echo "  make all            - Run the complete pipeline"
	@echo "  make clean          - Remove all generated files"
	@echo ""
	@echo "=========================================="

# Install dependencies
setup:
	@echo "=========================================="
	@echo "Installing Python dependencies..."
	@echo "=========================================="
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	@echo ""
	@echo "Setup complete!"
	@echo ""

# Download dataset
download-data: $(RAW_DATA)

$(RAW_DATA): $(DOWNLOAD_SCRIPT)
	@echo "=========================================="
	@echo "Downloading Titanic dataset..."
	@echo "=========================================="
	$(PYTHON) $(DOWNLOAD_SCRIPT)
	@echo ""

# Preprocess dataset
preprocess: $(PROCESSED_DATA)

$(PROCESSED_DATA): $(RAW_DATA) $(PREPROCESS_SCRIPT)
	@echo "=========================================="
	@echo "Preprocessing dataset..."
	@echo "=========================================="
	$(PYTHON) $(PREPROCESS_SCRIPT)
	@echo ""

# Feature engineering
features: $(FEATURE_DATA)

$(FEATURE_DATA): $(PROCESSED_DATA) $(FEATURE_SCRIPT)
	@echo "=========================================="
	@echo "Performing feature engineering..."
	@echo "=========================================="
	$(PYTHON) $(FEATURE_SCRIPT)
	@echo ""

# Train model
train: $(MODEL)

$(MODEL): $(FEATURE_DATA) $(TRAIN_SCRIPT)
	@echo "=========================================="
	@echo "Training model ($(MODEL_TYPE))..."
	@echo "=========================================="
	$(PYTHON) $(TRAIN_SCRIPT) $(MODEL_TYPE)
	@echo ""

# Generate predictions
predict: $(PREDICTIONS)

$(PREDICTIONS): $(MODEL) $(TEST_DATA) $(PREDICT_SCRIPT)
	@echo "=========================================="
	@echo "Generating predictions..."
	@echo "=========================================="
	$(PYTHON) $(PREDICT_SCRIPT)
	@echo ""

# Evaluate model
evaluate: $(EVALUATION)

$(EVALUATION): $(PREDICTIONS) $(EVALUATE_SCRIPT)
	@echo "=========================================="
	@echo "Evaluating model performance..."
	@echo "=========================================="
	$(PYTHON) $(EVALUATE_SCRIPT)
	@echo ""
	@echo "Evaluation complete! Check $(EVALUATION) for results."
	@echo ""

# Run entire pipeline
all: setup download-data preprocess features train predict evaluate
	@echo "=========================================="
	@echo "Pipeline execution complete!"
	@echo "=========================================="
	@echo ""
	@echo "Results are available in the '$(RESULTS)' directory:"
	@echo "  - $(PREDICTIONS)"
	@echo "  - $(EVALUATION)"
	@echo ""
	@echo "Model saved to: $(MODEL)"
	@echo ""

# Clean generated files
clean:
	@echo "=========================================="
	@echo "Cleaning generated files..."
	@echo "=========================================="
	@if exist "$(DATA_RAW)" rmdir /s /q $(DATA_RAW) 2>nul
	@if exist "$(DATA_PROCESSED)" rmdir /s /q $(DATA_PROCESSED) 2>nul
	@if exist "$(FEATURES)" rmdir /s /q $(FEATURES) 2>nul
	@if exist "$(MODELS)" rmdir /s /q $(MODELS) 2>nul
	@if exist "$(RESULTS)" rmdir /s /q $(RESULTS) 2>nul
	@echo ""
	@echo "Cleanup complete!"
	@echo ""
