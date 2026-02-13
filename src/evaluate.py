"""
Evaluate model performance
- Calculate metrics: accuracy, precision, recall, F1-score
- Generate confusion matrix
- Save evaluation results
"""
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

def evaluate_predictions(predictions_path, output_path):
    """
    Evaluate model predictions and save metrics
    
    Args:
        predictions_path: Path to predictions CSV
        output_path: Path to save evaluation metrics
    """
    print("Starting model evaluation...")
    
    # Load predictions
    if not os.path.exists(predictions_path):
        print(f"Error: Predictions file not found at {predictions_path}")
        return False
    
    print(f"Loading predictions from: {predictions_path}")
    df = pd.read_csv(predictions_path)
    print(f"Predictions shape: {df.shape}")
    
    # Check if we have actual labels
    if 'actual' not in df.columns or 'prediction' not in df.columns:
        print("Error: 'actual' or 'prediction' column not found")
        return False
    
    y_true = df['actual']
    y_pred = df['prediction']
    
    print(f"Evaluating {len(y_true)} predictions...")
    
    # Calculate metrics
    print("\nCalculating evaluation metrics...")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 0    1")
    print(f"Actual 0       {cm[0, 0]:4d} {cm[0, 1]:4d}")
    print(f"       1       {cm[1, 0]:4d} {cm[1, 1]:4d}")
    
    # True Negatives, False Positives, False Negatives, True Positives
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = recall  # Same as recall
    
    # Calculate ROC AUC if probabilities are available
    roc_auc = None
    if 'probability_survived' in df.columns:
        y_prob = df['probability_survived']
        roc_auc = roc_auc_score(y_true, y_prob)
        print(f"ROC AUC:   {roc_auc:.4f}")
    
    # Get classification report
    class_report = classification_report(y_true, y_pred, target_names=['Not Survived', 'Survived'])
    print("\nClassification Report:")
    print(class_report)
    
    # Save evaluation metrics to file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Model Evaluation Metrics\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Summary Metrics:\n")
        f.write("-" * 60 + "\n")
        f.write(f"Accuracy:     {accuracy:.4f}\n")
        f.write(f"Precision:    {precision:.4f}\n")
        f.write(f"Recall:       {recall:.4f}\n")
        f.write(f"F1-Score:     {f1:.4f}\n")
        f.write(f"Specificity:  {specificity:.4f}\n")
        f.write(f"Sensitivity:  {sensitivity:.4f}\n")
        
        if roc_auc is not None:
            f.write(f"ROC AUC:      {roc_auc:.4f}\n")
        
        f.write("\n")
        f.write("Confusion Matrix:\n")
        f.write("-" * 60 + "\n")
        f.write(f"                 Predicted\n")
        f.write(f"                 Not Survived  Survived\n")
        f.write(f"Actual\n")
        f.write(f"Not Survived       {tn:4d}          {fp:4d}\n")
        f.write(f"Survived           {fn:4d}          {tp:4d}\n")
        
        f.write("\n")
        f.write("Detailed Metrics:\n")
        f.write("-" * 60 + "\n")
        f.write(f"True Positives:   {tp}\n")
        f.write(f"True Negatives:   {tn}\n")
        f.write(f"False Positives:  {fp}\n")
        f.write(f"False Negatives:  {fn}\n")
        
        f.write("\n")
        f.write("Classification Report:\n")
        f.write("-" * 60 + "\n")
        f.write(class_report)
        
        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total Predictions: {len(y_true)}\n")
        f.write(f"Correct Predictions: {int(accuracy * len(y_true))}\n")
        f.write(f"Incorrect Predictions: {int((1 - accuracy) * len(y_true))}\n")
        f.write("=" * 60 + "\n")
    
    print(f"\nEvaluation metrics saved to: {output_path}")
    
    # Create and save confusion matrix visualization
    try:
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        tick_marks = np.arange(2)
        plt.xticks(tick_marks, ['Not Survived', 'Survived'])
        plt.yticks(tick_marks, ['Not Survived', 'Survived'])
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(2):
            for j in range(2):
                plt.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(os.path.dirname(output_path), 'confusion_matrix.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix plot saved to: {plot_path}")
        plt.close()
        
    except Exception as e:
        print(f"Warning: Could not create confusion matrix plot: {str(e)}")
    
    # Create ROC curve if probabilities available
    if roc_auc is not None:
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            
            # Save plot
            roc_plot_path = os.path.join(os.path.dirname(output_path), 'roc_curve.png')
            plt.savefig(roc_plot_path, dpi=150, bbox_inches='tight')
            print(f"ROC curve plot saved to: {roc_plot_path}")
            plt.close()
            
        except Exception as e:
            print(f"Warning: Could not create ROC curve plot: {str(e)}")
    
    print("\nModel evaluation complete!")
    return True

if __name__ == "__main__":
    predictions_path = os.path.join('results', 'predictions.csv')
    output_path = os.path.join('results', 'evaluation_metrics.txt')
    
    success = evaluate_predictions(predictions_path, output_path)
    sys.exit(0 if success else 1)
