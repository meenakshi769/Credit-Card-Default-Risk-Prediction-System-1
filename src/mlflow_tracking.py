
import mlflow

# Set experiment name
mlflow.set_experiment("Credit Card Default Prediction")

# Start an MLflow run
with mlflow.start_run():

    # Log model parameters
    mlflow.log_param("model", "Random Forest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", "None")
    mlflow.log_param("min_samples_split", 2)
    mlflow.log_param("min_samples_leaf", 2)

    # Log model performance metrics
    mlflow.log_metric("test_accuracy", 0.8163)
    mlflow.log_metric("cross_validation_f1", 0.4767)

    print("Experiment logged successfully!")

