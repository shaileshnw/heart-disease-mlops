import pandas as pd
import requests
from pathlib import Path

def download_heart_disease_data():
    """Download Heart Disease UCI dataset"""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    # Column names as per dataset documentation
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    # Download data
    response = requests.get(url)
    
    # Create data directory if not exists
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    with open("data/raw/heart.csv", "w") as f:
        f.write(response.text)
    
    # Load and clean data
    df = pd.read_csv("data/raw/heart.csv", names=column_names, na_values='?')
    
    # Convert target to binary (0: no disease, 1: disease)
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    
    # Save cleaned version
    df.to_csv("data/processed/heart_cleaned.csv", index=False)
    print(f"Dataset downloaded and saved. Shape: {df.shape}")
    
    return df

if __name__ == "__main__":
    download_heart_disease_data()