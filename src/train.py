"""
Train Machine Learning Model on Titanic dataset
- Train Random Forest or SVM classifier
- Save trained model
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def train_model(input_path, model_path, model_type='random_forest'):
    """
    Train a machine learning model
    
    Args:
        input_path: Path to engineered features
        model_path: Path to save trained model
        model_type: Type of model ('random_forest' or 'svm')
    """
    print(f"Starting model training with {model_type}...")
    
    # Load engineered features
    df = pd.read_csv(input_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Separate features and target
    if 'survived' not in df.columns:
        print("Error: 'survived' column not found in dataset")
        return False
    
    X = df.drop('survived', axis=1)
    y = df['survived']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Initialize model
    if model_type.lower() == 'random_forest':
        print("\nTraining Random Forest Classifier...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    elif model_type.lower() == 'svm':
        print("\nTraining Support Vector Machine...")
        model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            random_state=42
        )
    else:
        print(f"Error: Unknown model type '{model_type}'")
        return False
    
    # Train the model
    print("Fitting model to training data...")
    model.fit(X_train, y_train)
    
    # Evaluate on training set
    train_predictions = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_predictions)
    print(f"\nTraining Accuracy: {train_accuracy:.4f}")
    
    # Evaluate on test set
    test_predictions = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Print classification report
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, test_predictions, target_names=['Not Survived', 'Survived']))
    
    # Feature importance (for Random Forest)
    if model_type.lower() == 'random_forest':
        print("\nFeature Importances:")
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        print(feature_importance.to_string(index=False))
    
    # Save the model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save feature names for later use
    feature_names_path = os.path.join(os.path.dirname(model_path), 'feature_names.txt')
    with open(feature_names_path, 'w') as f:
        f.write(','.join(X.columns))
    print(f"Feature names saved to: {feature_names_path}")
    
    # Save train-test split for evaluation
    test_data_path = os.path.join(os.path.dirname(model_path), 'test_data.csv')
    test_df = X_test.copy()
    test_df['survived'] = y_test
    test_df.to_csv(test_data_path, index=False)
    print(f"Test data saved to: {test_data_path}")
    
    print("\nModel training complete!")
    return True

if __name__ == "__main__":
    input_path = os.path.join('features', 'titanic_features.csv')
    model_path = os.path.join('models', 'titanic_model.pkl')
    
    # Default to Random Forest, can be changed via command line
    model_type = 'random_forest'
    if len(sys.argv) > 1:
        model_type = sys.argv[1]
    
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        sys.exit(1)
    
    success = train_model(input_path, model_path, model_type)
    sys.exit(0 if success else 1)
