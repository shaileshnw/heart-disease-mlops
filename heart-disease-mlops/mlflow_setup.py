import mlflow
from mlflow.tracking import MlflowClient

def setup_mlflow():
    """Setup MLflow tracking server"""
    # Start MLflow server (run in terminal):
    # mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./artifacts --host 0.0.0.0 --port 5000
    
    # Set tracking URI
    mlflow.set_tracking_uri("http://localhost:5000")
    
    # Create experiment if not exists
    client = MlflowClient()
    experiment = client.get_experiment_by_name("Heart_Disease_Prediction")
    
    if experiment is None:
        experiment_id = client.create_experiment("Heart_Disease_Prediction")
    else:
        experiment_id = experiment.experiment_id
    
    return experiment_id

def get_best_run():
    """Retrieve the best run from MLflow"""
    client = MlflowClient()
    
    # Get all runs for the experiment
    experiment = client.get_experiment_by_name("Heart_Disease_Prediction")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.roc_auc DESC"]
    )
    
    if runs:
        best_run = runs[0]
        print(f"\nBest Run: {best_run.info.run_id}")
        print(f"Model: {best_run.data.tags.get('mlflow.runName')}")
        print(f"ROC AUC: {best_run.data.metrics.get('roc_auc'):.4f}")
        
        # Download the best model
        model_uri = f"runs:/{best_run.info.run_id}/model"
        mlflow.sklearn.load_model(model_uri)
        
        return best_run
    
    return None