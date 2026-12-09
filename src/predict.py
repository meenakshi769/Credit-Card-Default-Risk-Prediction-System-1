import joblib
import pandas as pd

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PIPELINE_PATH = BASE_DIR / "models" / "credit_default_pipeline.pkl"


# Load saved ML pipeline
model = joblib.load(PIPELINE_PATH)


def predict_default(input_data):
    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    probability = model.predict_proba(input_df)[0][1]

    result = {
        "prediction": int(prediction[0]),
        "default_probability": round(float(probability) * 100, 2)
    }

    return result

if __name__ == "__main__":

    DATA_PATH = BASE_DIR / "data" / "Clean_Credit_Card_Default_Dataset.csv"

    df = pd.read_csv(DATA_PATH)

    sample_input = df.drop(columns=['default', 'id']).iloc[0].to_dict()

    result = predict_default(sample_input)

    print("Prediction Result:", result)