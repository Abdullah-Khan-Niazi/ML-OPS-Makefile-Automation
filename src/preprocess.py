"""
Preprocess Titanic dataset
- Handle missing values
- Encode categorical variables
- Basic data cleaning
"""
import pandas as pd
import numpy as np
import os
import sys

def preprocess_data(input_path, output_path):
    """
    Preprocess the Titanic dataset
    
    Args:
        input_path: Path to raw data
        output_path: Path to save processed data
    """
    print("Starting data preprocessing...")
    
    # Load raw data
    df = pd.read_csv(input_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Create a copy for processing
    df_processed = df.copy()
    
    # Handle missing values
    print("\nHandling missing values...")
    
    # Fill missing age values with median
    if 'age' in df_processed.columns:
        median_age = df_processed['age'].median()
        df_processed['age'].fillna(median_age, inplace=True)
        print(f"  - Filled {df['age'].isna().sum()} missing age values with median: {median_age}")
    
    # Fill missing embarked values with mode
    if 'embarked' in df_processed.columns:
        mode_embarked = df_processed['embarked'].mode()[0] if not df_processed['embarked'].mode().empty else 'S'
        df_processed['embarked'].fillna(mode_embarked, inplace=True)
        print(f"  - Filled missing embarked values with mode: {mode_embarked}")
    
    # Fill missing fare values with median
    if 'fare' in df_processed.columns:
        median_fare = df_processed['fare'].median()
        df_processed['fare'].fillna(median_fare, inplace=True)
        print(f"  - Filled missing fare values with median: {median_fare}")
    
    # Encode categorical variables
    print("\nEncoding categorical variables...")
    
    # Encode sex: male=0, female=1
    if 'sex' in df_processed.columns:
        df_processed['sex_encoded'] = df_processed['sex'].map({'male': 0, 'female': 1})
        print("  - Encoded 'sex' column (male=0, female=1)")
    
    # Encode embarked: S=0, C=1, Q=2
    if 'embarked' in df_processed.columns:
        embarked_mapping = {'S': 0, 'C': 1, 'Q': 2}
        df_processed['embarked_encoded'] = df_processed['embarked'].map(embarked_mapping)
        print(f"  - Encoded 'embarked' column: {embarked_mapping}")
    
    # Select relevant columns for ML
    # Keep both original and encoded versions for feature engineering
    columns_to_keep = []
    essential_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
    
    for col in essential_cols:
        if col in df_processed.columns:
            columns_to_keep.append(col)
    
    # Add encoded columns
    if 'sex_encoded' in df_processed.columns:
        columns_to_keep.append('sex_encoded')
    if 'embarked_encoded' in df_processed.columns:
        columns_to_keep.append('embarked_encoded')
    
    # Keep original columns for feature engineering
    for col in ['sex', 'embarked', 'class', 'who', 'deck', 'embark_town', 'alive', 'alone', 'adult_male']:
        if col in df_processed.columns:
            columns_to_keep.append(col)
    
    df_processed = df_processed[columns_to_keep]
    
    # Save processed data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_processed.to_csv(output_path, index=False)
    
    print(f"\nPreprocessing complete!")
    print(f"Processed dataset shape: {df_processed.shape}")
    print(f"Columns: {list(df_processed.columns)}")
    print(f"Saved to: {output_path}")
    
    # Print summary statistics
    print("\nMissing values after preprocessing:")
    print(df_processed.isnull().sum())
    
    return True

if __name__ == "__main__":
    input_path = os.path.join('data', 'raw', 'titanic.csv')
    output_path = os.path.join('data', 'processed', 'titanic_processed.csv')
    
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        sys.exit(1)
    
    success = preprocess_data(input_path, output_path)
    sys.exit(0 if success else 1)
