"""
Feature Engineering for Titanic dataset
- Create new features
- Feature selection
- Prepare final feature set
"""
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler

def engineer_features(input_path, output_path):
    """
    Perform feature engineering on preprocessed data
    
    Args:
        input_path: Path to preprocessed data
        output_path: Path to save engineered features
    """
    print("Starting feature engineering...")
    
    # Load preprocessed data
    df = pd.read_csv(input_path)
    print(f"Loaded preprocessed dataset with shape: {df.shape}")
    
    # Create a copy for feature engineering
    df_features = df.copy()
    
    # Feature 1: Family Size
    print("\nCreating new features...")
    if 'sibsp' in df_features.columns and 'parch' in df_features.columns:
        df_features['family_size'] = df_features['sibsp'] + df_features['parch'] + 1
        print("  - Created 'family_size' feature (sibsp + parch + 1)")
    
    # Feature 2: Is Alone (binary)
    if 'family_size' in df_features.columns:
        df_features['is_alone'] = (df_features['family_size'] == 1).astype(int)
        print("  - Created 'is_alone' feature")
    
    # Feature 3: Fare per person
    if 'fare' in df_features.columns and 'family_size' in df_features.columns:
        df_features['fare_per_person'] = df_features['fare'] / df_features['family_size']
        # Handle any potential division issues
        df_features['fare_per_person'].fillna(df_features['fare'], inplace=True)
        print("  - Created 'fare_per_person' feature")
    
    # Feature 4: Age groups
    if 'age' in df_features.columns:
        df_features['age_group'] = pd.cut(df_features['age'], 
                                          bins=[0, 12, 18, 35, 60, 100],
                                          labels=[0, 1, 2, 3, 4])
        df_features['age_group'] = df_features['age_group'].astype(int)
        print("  - Created 'age_group' feature (5 categories)")
    
    # Feature 5: Fare groups
    if 'fare' in df_features.columns:
        df_features['fare_group'] = pd.qcut(df_features['fare'], q=4, labels=[0, 1, 2, 3], duplicates='drop')
        df_features['fare_group'] = df_features['fare_group'].astype(int)
        print("  - Created 'fare_group' feature (4 quartiles)")
    
    # Select final features for modeling
    print("\nSelecting features for modeling...")
    
    # Define feature columns (excluding target and original categorical)
    feature_columns = [
        'pclass', 'age', 'sibsp', 'parch', 'fare',
        'sex_encoded', 'embarked_encoded',
        'family_size', 'is_alone', 'fare_per_person',
        'age_group', 'fare_group'
    ]
    
    # Filter to only include columns that exist
    feature_columns = [col for col in feature_columns if col in df_features.columns]
    
    # Prepare final dataset
    if 'survived' in df_features.columns:
        final_columns = ['survived'] + feature_columns
    else:
        final_columns = feature_columns
    
    df_final = df_features[final_columns].copy()
    
    # Handle any remaining missing values
    df_final.fillna(df_final.median(), inplace=True)
    
    # Feature Scaling (for features that benefit from it)
    print("\nApplying feature scaling...")
    scaler = StandardScaler()
    
    # Scale continuous features
    continuous_features = ['age', 'fare', 'fare_per_person']
    continuous_features = [col for col in continuous_features if col in df_final.columns]
    
    if continuous_features:
        df_final[continuous_features] = scaler.fit_transform(df_final[continuous_features])
        print(f"  - Scaled features: {continuous_features}")
    
    # Save engineered features
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path, index=False)
    
    print(f"\nFeature engineering complete!")
    print(f"Final dataset shape: {df_final.shape}")
    print(f"Features: {[col for col in df_final.columns if col != 'survived']}")
    print(f"Saved to: {output_path}")
    
    # Print feature statistics
    print("\nFeature statistics:")
    print(df_final.describe())
    
    return True

if __name__ == "__main__":
    input_path = os.path.join('data', 'processed', 'titanic_processed.csv')
    output_path = os.path.join('features', 'titanic_features.csv')
    
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        sys.exit(1)
    
    success = engineer_features(input_path, output_path)
    sys.exit(0 if success else 1)
