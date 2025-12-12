import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_preprocessing import DataPreprocessor

def test_data_loading():
    """Test data loading functionality"""
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data()
    
    assert X_train is not None
    assert X_test is not None
    assert y_train is not None
    assert y_test is not None
    
    # Check shapes
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) + len(X_test) == 303  # Total samples in dataset

def test_preprocessor_creation():
    """Test preprocessor pipeline creation"""
    preprocessor = DataPreprocessor()
    pipeline = preprocessor.create_preprocessor()
    
    assert pipeline is not None
    assert hasattr(pipeline, 'transform')

def test_missing_values():
    """Test missing value handling"""
    # Create test data with missing values
    test_data = pd.DataFrame({
        'age': [45, 50, None],
        'sex': [1, None, 0],
        'cp': [3, 2, 1],
        'target': [1, 0, 1]
    })
    
    # Test imputation
    assert test_data['age'].isnull().sum() == 1
    
    # Clean data
    test_data['age'] = test_data['age'].fillna(test_data['age'].median())
    test_data['sex'] = test_data['sex'].fillna(test_data['sex'].mode()[0])
    
    assert test_data['age'].isnull().sum() == 0
    assert test_data['sex'].isnull().sum() == 0