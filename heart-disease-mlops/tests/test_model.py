import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def test_model_training():
    """Test model training functionality"""
    # Create synthetic data
    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=5,
        random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    # Make predictions
    predictions = model.predict(X[:5])
    probabilities = model.predict_proba(X[:5])
    
    assert predictions is not None
    assert probabilities is not None
    assert len(predictions) == 5
    assert probabilities.shape == (5, 2)
    
    # Check probability sum to 1
    for prob in probabilities:
        assert np.isclose(prob.sum(), 1.0)

def test_model_metrics():
    """Test model evaluation metrics"""
    from sklearn.metrics import accuracy_score, roc_auc_score
    
    # True labels and predictions
    y_true = [0, 1, 0, 1, 0]
    y_pred = [0, 1, 0, 0, 1]
    y_proba = [0.1, 0.9, 0.2, 0.4, 0.6]
    
    accuracy = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    
    assert 0 <= accuracy <= 1
    assert 0 <= roc_auc <= 1