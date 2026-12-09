import joblib
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.preprocessing import create_features, select_features


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Clean_Credit_Card_Default_Dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "final_credit_default_model.pkl"
PIPELINE_PATH = BASE_DIR / "models" / "credit_default_pipeline.pkl"


# Load dataset and trained model
df = pd.read_csv(DATA_PATH)
final_model = joblib.load(MODEL_PATH)

X = df.drop(columns=['default', 'id'])


# Create ML pipeline
ml_pipeline = Pipeline([
    ('feature_engineering', FunctionTransformer(create_features)),
    ('feature_selection', FunctionTransformer(select_features)),
    ('model', final_model)
])


# Save pipeline
joblib.dump(ml_pipeline, PIPELINE_PATH)

print("ML Pipeline created and saved successfully!")
print("Pipeline location:", PIPELINE_PATH)