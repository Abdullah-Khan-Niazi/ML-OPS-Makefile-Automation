"""
Generate predictions using trained model
"""
import pandas as pd
import numpy as np
import os
import sys
import joblib

def generate_predictions(model_path, data_path, output_path):
    """
    Generate predictions using trained model
    
    Args:
        model_path: Path to trained model
        data_path: Path to test data
        output_path: Path to save predictions
    """
    print("Starting prediction generation...")
    
    # Load trained model
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return False
    
    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)
    
    # Load test data
    if not os.path.exists(data_path):
        print(f"Error: Test data not found at {data_path}")
        return False
    
    print(f"Loading test data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Test data shape: {df.shape}")
    
    # Separate features and target (if present)
    if 'survived' in df.columns:
        X = df.drop('survived', axis=1)
        y_true = df['survived']
        has_true_labels = True
    else:
        X = df
        y_true = None
        has_true_labels = False
    
    print(f"Features shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions = model.predict(X)
    
    # Get prediction probabilities if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X)
        print("Prediction probabilities generated")
    else:
        probabilities = None
        print("Model does not support probability predictions")
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'prediction': predictions
    })
    
    if probabilities is not None:
        results_df['probability_not_survived'] = probabilities[:, 0]
        results_df['probability_survived'] = probabilities[:, 1]
    
    if has_true_labels:
        results_df['actual'] = y_true.values
        results_df['correct'] = (results_df['prediction'] == results_df['actual']).astype(int)
    
    # Add original features for reference
    for col in X.columns:
        results_df[f'feature_{col}'] = X[col].values
    
    # Save predictions
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)
    
    print(f"\nPredictions saved to: {output_path}")
    print(f"Total predictions: {len(predictions)}")
    print(f"Predicted survived: {sum(predictions == 1)}")
    print(f"Predicted not survived: {sum(predictions == 0)}")
    
    if has_true_labels:
        accuracy = sum(results_df['correct']) / len(results_df)
        print(f"Prediction accuracy: {accuracy:.4f}")
    
    # Save summary
    summary_path = os.path.join(os.path.dirname(output_path), 'prediction_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Prediction Summary\n")
        f.write("==================\n\n")
        f.write(f"Total predictions: {len(predictions)}\n")
        f.write(f"Predicted survived: {sum(predictions == 1)}\n")
        f.write(f"Predicted not survived: {sum(predictions == 0)}\n")
        f.write(f"Survival rate: {sum(predictions == 1) / len(predictions):.2%}\n\n")
        
        if has_true_labels:
            f.write(f"Actual survived: {sum(y_true == 1)}\n")
            f.write(f"Actual not survived: {sum(y_true == 0)}\n")
            f.write(f"Prediction accuracy: {accuracy:.4f}\n")
    
    print(f"Prediction summary saved to: {summary_path}")
    
    print("\nPrediction generation complete!")
    return True

if __name__ == "__main__":
    model_path = os.path.join('models', 'titanic_model.pkl')
    data_path = os.path.join('models', 'test_data.csv')
    output_path = os.path.join('results', 'predictions.csv')
    
    success = generate_predictions(model_path, data_path, output_path)
    sys.exit(0 if success else 1)
