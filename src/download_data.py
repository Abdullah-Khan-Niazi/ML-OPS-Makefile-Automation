"""
Download Titanic dataset from Seaborn or create a sample dataset
"""
import pandas as pd
import os
import sys

def download_titanic_data():
    """Download and save Titanic dataset"""
    try:
        # Try to import seaborn for dataset
        import seaborn as sns
        
        print("Downloading Titanic dataset...")
        df = sns.load_dataset('titanic')
        
        # Create output directory if it doesn't exist
        output_dir = os.path.join('data', 'raw')
        os.makedirs(output_dir, exist_ok=True)
        
        # Save to CSV
        output_path = os.path.join(output_dir, 'titanic.csv')
        df.to_csv(output_path, index=False)
        
        print(f"Dataset successfully downloaded and saved to {output_path}")
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        return True
        
    except Exception as e:
        print(f"Error downloading dataset: {str(e)}")
        print("Creating fallback dataset...")
        
        # Create a minimal fallback dataset structure
        # This ensures the pipeline can still run
        sample_data = {
            'survived': [0, 1, 1, 1, 0],
            'pclass': [3, 1, 3, 1, 3],
            'sex': ['male', 'female', 'female', 'female', 'male'],
            'age': [22.0, 38.0, 26.0, 35.0, 35.0],
            'sibsp': [1, 1, 0, 1, 0],
            'parch': [0, 0, 0, 0, 0],
            'fare': [7.25, 71.28, 7.92, 53.10, 8.05],
            'embarked': ['S', 'C', 'S', 'S', 'S'],
            'class': ['Third', 'First', 'Third', 'First', 'Third'],
            'who': ['man', 'woman', 'woman', 'woman', 'man'],
            'adult_male': [True, False, False, False, True],
            'deck': [None, 'C', None, 'C', None],
            'embark_town': ['Southampton', 'Cherbourg', 'Southampton', 'Southampton', 'Southampton'],
            'alive': ['no', 'yes', 'yes', 'yes', 'no'],
            'alone': [False, False, True, False, True]
        }
        
        df = pd.DataFrame(sample_data)
        output_dir = os.path.join('data', 'raw')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'titanic.csv')
        df.to_csv(output_path, index=False)
        
        print(f"Fallback dataset saved to {output_path}")
        return True

if __name__ == "__main__":
    success = download_titanic_data()
    sys.exit(0 if success else 1)
