import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

class DataPreprocessor:
    def __init__(self):
        self.numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        self.categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        self.preprocessor = None
        
    def create_preprocessor(self):
        """Create preprocessing pipeline"""
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        return self.preprocessor
    
    def prepare_data(self, test_size=0.2, random_state=42):
        """Prepare train-test split"""
        # Load data
        df = pd.read_csv('data/processed/heart_cleaned.csv')
        
        # Handle missing values
        df['ca'] = df['ca'].fillna(df['ca'].median())
        df['thal'] = df['thal'].fillna(df['thal'].mode()[0])
        
        # Split features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, path='models/preprocessor.pkl'):
        """Save preprocessor for later use"""
        if self.preprocessor:
            joblib.dump(self.preprocessor, path)
            
    def load_preprocessor(self, path='models/preprocessor.pkl'):
        """Load saved preprocessor"""
        self.preprocessor = joblib.load(path)
        return self.preprocessor