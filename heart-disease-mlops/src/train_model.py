import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, roc_curve)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from datetime import datetime
from data_preprocessing import DataPreprocessor

class ModelTrainer:
    def __init__(self, experiment_name="Heart_Disease_Prediction"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        self.preprocessor = DataPreprocessor()
        self.best_model = None
        self.best_score = 0
        
    def train_models(self):
        """Train multiple models and track with MLflow"""
        # Prepare data
        X_train, X_test, y_train, y_test = self.preprocessor.prepare_data()
        
        # Create and fit preprocessor
        preprocessor = self.preprocessor.create_preprocessor()
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Save preprocessor
        self.preprocessor.save_preprocessor()
        
        # Define models to train
        models = {
            'Logistic_Regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'solver': ['lbfgs', 'liblinear']
                }
            },
            'Random_Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            },
            'Gradient_Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.01, 0.1],
                    'max_depth': [3, 5]
                }
            }
        }
        
        # Train and evaluate each model
        for model_name, model_info in models.items():
            with mlflow.start_run(run_name=model_name):
                print(f"\nTraining {model_name}...")
                
                # Hyperparameter tuning
                grid_search = GridSearchCV(
                    model_info['model'],
                    model_info['params'],
                    cv=5,
                    scoring='roc_auc',
                    n_jobs=-1
                )
                
                grid_search.fit(X_train_processed, y_train)
                
                # Get best model
                best_model = grid_search.best_estimator_
                
                # Predictions
                y_pred = best_model.predict(X_test_processed)
                y_pred_proba = best_model.predict_proba(X_test_processed)[:, 1]
                
                # Calculate metrics
                metrics = {
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred),
                    'recall': recall_score(y_test, y_pred),
                    'f1_score': f1_score(y_test, y_pred),
                    'roc_auc': roc_auc_score(y_test, y_pred_proba)
                }
                
                # Log parameters
                mlflow.log_params(grid_search.best_params_)
                
                # Log metrics
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
                
                # Log model
                mlflow.sklearn.log_model(best_model, model_name)
                
                # Save plots
                self._save_evaluation_plots(y_test, y_pred, y_pred_proba, model_name)
                
                # Update best model
                if metrics['roc_auc'] > self.best_score:
                    self.best_score = metrics['roc_auc']
                    self.best_model = best_model
                
                print(f"{model_name} - ROC AUC: {metrics['roc_auc']:.4f}")
                print(f"Best params: {grid_search.best_params_}")
        
        # Save best model
        if self.best_model:
            self._save_best_model()
            
    def _save_evaluation_plots(self, y_true, y_pred, y_pred_proba, model_name):
        """Save evaluation plots and log to MLflow"""
        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        cm_path = f'reports/{model_name}_confusion_matrix.png'
        plt.savefig(cm_path)
        mlflow.log_artifact(cm_path)
        plt.close()
        
        # ROC Curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc_score(y_true, y_pred_proba):.2f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        roc_path = f'reports/{model_name}_roc_curve.png'
        plt.savefig(roc_path)
        mlflow.log_artifact(roc_path)
        plt.close()
        
        # Feature Importance for tree-based models
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            feature_names = [f'feature_{i}' for i in range(len(self.best_model.feature_importances_))]
            importances = pd.DataFrame({
                'feature': feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)
            
            plt.barh(importances['feature'], importances['importance'])
            plt.xlabel('Importance')
            plt.title(f'Feature Importance - {model_name}')
            fi_path = f'reports/{model_name}_feature_importance.png'
            plt.savefig(fi_path)
            mlflow.log_artifact(fi_path)
            plt.close()
    
    def _save_best_model(self):
        """Save the best model and metadata"""
        # Save model
        joblib.dump(self.best_model, 'models/best_model.pkl')
        
        # Save metadata
        metadata = {
            'model_type': type(self.best_model).__name__,
            'training_date': datetime.now().isoformat(),
            'performance_metrics': {
                'roc_auc': float(self.best_score)
            }
        }
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nBest model saved with ROC AUC: {self.best_score:.4f}")

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_models()