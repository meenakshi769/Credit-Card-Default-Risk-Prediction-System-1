
import streamlit as st
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime
import logging

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOG_PATH = LOG_DIR / "prediction_logs.csv"
APP_LOG_PATH = LOG_DIR / "application.log"

DATA_PATH = BASE_DIR / "data" / "Clean_Credit_Card_Default_Dataset.csv"
EXPERIMENT_PATH = BASE_DIR / "experiments" / "experiment_log.csv"

# --------------------------------------------------
# ERROR LOGGING
# --------------------------------------------------

logger = logging.getLogger("credit_card_app")
logger.setLevel(logging.ERROR)

if not logger.handlers:
    file_handler = logging.FileHandler(APP_LOG_PATH)
    file_handler.setLevel(logging.ERROR)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

# --------------------------------------------------
# IMPORT PREDICTION FUNCTION
# --------------------------------------------------

from src.predict import predict_default

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("💳 Credit Default System")

# Dark Mode Toggle
dark_mode = st.sidebar.toggle(
    "🌙 Dark Mode",
    value=False,
    key="dark_mode_toggle"
)

# --------------------------------------------------
# THEME STYLING
# --------------------------------------------------

if dark_mode:

    st.markdown("""
    <style>
    .stApp {
        background-color: #111827;
        color: #F9FAFB;
    }

    [data-testid="stHeader"] {
        background-color: #111827;
    }

    [data-testid="stSidebar"] {
        background-color: #1F2937;
    }

    [data-testid="stSidebar"] * {
        color: #F9FAFB;
    }

    .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp p, .stApp label,
    .stApp span, .stApp li {
        color: #F9FAFB;
    }

    [data-testid="stMetric"] {
        background-color: #1F2937;
        padding: 15px;
        border-radius: 10px;
    }

    [data-testid="stDataFrame"] {
        background-color: #1F2937;
    }

    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] {
        background-color: #374151;
        color: #FFFFFF;
    }

    input, textarea {
        color: #FFFFFF !important;
    }

    .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
        border: none;
    }

    [data-testid="stAlert"] {
        background-color: #1F2937;
    }

    hr {
        border-color: #4B5563;
    }
    </style>
    """, unsafe_allow_html=True)

else:

    st.markdown("""
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #1F2937;
    }

    [data-testid="stHeader"] {
        background-color: #FFFFFF;
    }

    [data-testid="stSidebar"] {
        background-color: #F3F4F6;
    }

    .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp p, .stApp label,
    .stApp span, .stApp li {
        color: #1F2937;
    }

    [data-testid="stMetric"] {
        background-color: #F3F4F6;
        padding: 15px;
        border-radius: 10px;
    }

    .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border-radius: 8px;
        border: none;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
    }
    </style>
    """, unsafe_allow_html=True)


page = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "About Project",
        "Model Performance",
        "Dataset Overview",
        "Prediction History",
        "Experiment Tracking"
    ]
)

# ==================================================
# HOME PAGE
# ==================================================

if page == "Home":

    st.title("Credit Card Default Risk Prediction")

    st.write(
        "Enter customer financial details to predict "
        "the probability of credit card default."
    )

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:

        limit_bal = st.number_input(
            "Credit Limit",
            min_value=0,
            value=50000
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        pay_0 = st.number_input(
            "Payment Status (Current Month)",
            min_value=-2,
            max_value=8,
            value=0
        )

        pay_2 = st.number_input(
            "Payment Status (Previous Month)",
            min_value=-2,
            max_value=8,
            value=0
        )

        pay_3 = st.number_input(
            "Payment Status (2 Months Ago)",
            min_value=-2,
            max_value=8,
            value=0
        )

        pay_4 = st.number_input(
            "Payment Status (3 Months Ago)",
            min_value=-2,
            max_value=8,
            value=0
        )

        pay_5 = st.number_input(
            "Payment Status (4 Months Ago)",
            min_value=-2,
            max_value=8,
            value=0
        )

        pay_6 = st.number_input(
            "Payment Status (5 Months Ago)",
            min_value=-2,
            max_value=8,
            value=0
        )

    with col2:

        bill_amt1 = st.number_input("Bill Amount 1", value=20000)
        bill_amt2 = st.number_input("Bill Amount 2", value=18000)
        bill_amt3 = st.number_input("Bill Amount 3", value=15000)
        bill_amt4 = st.number_input("Bill Amount 4", value=12000)
        bill_amt5 = st.number_input("Bill Amount 5", value=10000)
        bill_amt6 = st.number_input("Bill Amount 6", value=8000)

        pay_amt1 = st.number_input("Payment Amount 1", value=2000)
        pay_amt2 = st.number_input("Payment Amount 2", value=2000)
        pay_amt3 = st.number_input("Payment Amount 3", value=2000)
        pay_amt4 = st.number_input("Payment Amount 4", value=2000)
        pay_amt5 = st.number_input("Payment Amount 5", value=2000)
        pay_amt6 = st.number_input("Payment Amount 6", value=2000)

    input_data = {
        "limit_bal": limit_bal,
        "age": age,
        "pay_0": pay_0,
        "pay_2": pay_2,
        "pay_3": pay_3,
        "pay_4": pay_4,
        "pay_5": pay_5,
        "pay_6": pay_6,
        "bill_amt1": bill_amt1,
        "bill_amt2": bill_amt2,
        "bill_amt3": bill_amt3,
        "bill_amt4": bill_amt4,
        "bill_amt5": bill_amt5,
        "bill_amt6": bill_amt6,
        "pay_amt1": pay_amt1,
        "pay_amt2": pay_amt2,
        "pay_amt3": pay_amt3,
        "pay_amt4": pay_amt4,
        "pay_amt5": pay_amt5,
        "pay_amt6": pay_amt6
    }

    st.divider()

    if st.button("Predict Default Risk"):

        try:

            result = predict_default(input_data)

            prediction = result["prediction"]
            probability = result["default_probability"]

            if prediction == 1:
                st.error("⚠️ Likely to Default")
            else:
                st.success("✅ Unlikely to Default")

            st.metric(
                "Default Probability",
                f"{probability:.2f}%"
            )

            st.progress(
                min(max(probability / 100, 0.0), 1.0)
            )

            # Save prediction to CSV
            prediction_record = {
                "Date and Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Prediction": (
                    "Likely to Default"
                    if prediction == 1
                    else "Unlikely to Default"
                ),
                "Default Probability": f"{probability:.2f}%"
            }

            new_record = pd.DataFrame([prediction_record])

            if LOG_PATH.exists():

                new_record.to_csv(
                    LOG_PATH,
                    mode="a",
                    header=False,
                    index=False
                )

            else:

                new_record.to_csv(
                    LOG_PATH,
                    index=False
                )

            st.success("Prediction saved successfully!")

        except Exception:

            logger.exception(
                "Error occurred during prediction."
            )

            st.error(
                "An error occurred while making the prediction. "
                "Please check logs/application.log."
            )


# ==================================================
# ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    st.title("About the Project")

    st.write("""
    ### Credit Card Default Risk Prediction System

    This project uses Machine Learning to predict whether a
    credit card customer is likely to default on their payment.

    ### Project Objectives

    - Analyze customer financial information.
    - Identify patterns associated with credit card default.
    - Train and evaluate Machine Learning models.
    - Predict default probability for new customers.
    - Provide an interactive Streamlit application.

    ### Final Machine Learning Model

    Random Forest Classifier

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.subheader("Selected Features")

    st.write("""
    The final model uses 15 selected features, including:

    - Credit limit
    - Age
    - Payment status
    - Bill amounts
    - Payment amounts
    - Total payment amount
    - Credit utilization
    - Payment-to-bill ratio
    - Delayed payment count
    """)


# ==================================================
# MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results of the final Random Forest model."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Test Accuracy", "81.63%")

    with col2:
        st.metric("Cross-Validation F1 Score", "0.4767")

    st.subheader("Classification Report")

    report = pd.DataFrame({
        "Class": ["No Default (0)", "Default (1)"],
        "Precision": [0.82, 0.65],
        "Recall": [0.97, 0.37],
        "F1 Score": [0.89, 0.47],
        "Support": [4673, 1327]
    })

    st.dataframe(report, use_container_width=True)

    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[4409, 264], [838, 489]],
        index=["Actual No Default", "Actual Default"],
        columns=["Predicted No Default", "Predicted Default"]
    )

    st.dataframe(
        confusion_matrix,
        use_container_width=True
    )

    st.write(
        "The model correctly predicted 4,409 customers "
        "who did not default and 489 customers who defaulted."
    )


# ==================================================
# DATASET OVERVIEW PAGE
# ==================================================

elif page == "Dataset Overview":

    st.title("Dataset Overview")

    try:

        df = load_dataset()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Records", f"{df.shape[0]:,}")

        with col2:
            st.metric("Total Features", 29)

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Default Distribution")

        distribution = (
            df["default"]
            .value_counts()
            .sort_index()
        )

        chart_data = pd.DataFrame({
            "Customer Type": [
                "No Default",
                "Default"
            ],
            "Number of Customers": [
                distribution.get(0, 0),
                distribution.get(1, 0)
            ]
        })

        st.bar_chart(
            chart_data.set_index("Customer Type")
        )

        st.subheader("Target Variable")

        st.write("""
        - 0: Customer did not default.
        - 1: Customer defaulted.
        """)

    except Exception:

        logger.exception("Error loading dataset.")
        st.error("Unable to load the dataset.")


# ==================================================
# PREDICTION HISTORY PAGE
# ==================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "View all predictions recorded by the application."
    )

    if LOG_PATH.exists():

        try:

            history = pd.read_csv(LOG_PATH)

            if not history.empty:

                total_predictions = len(history)

                likely = (
                    history["Prediction"] == "Likely to Default"
                ).sum()

                unlikely = (
                    history["Prediction"] == "Unlikely to Default"
                ).sum()

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Predictions",
                        total_predictions
                    )

                with col2:
                    st.metric(
                        "Likely to Default",
                        int(likely)
                    )

                with col3:
                    st.metric(
                        "Unlikely to Default",
                        int(unlikely)
                    )

                st.subheader("Prediction Distribution")

                distribution = pd.DataFrame({
                    "Prediction": [
                        "Likely to Default",
                        "Unlikely to Default"
                    ],
                    "Count": [
                        int(likely),
                        int(unlikely)
                    ]
                })

                st.bar_chart(
                    distribution.set_index("Prediction")
                )

                st.subheader("Previous Predictions")

                st.dataframe(
                    history,
                    use_container_width=True
                )

                csv_data = history.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction History",
                    data=csv_data,
                    file_name="prediction_history.csv",
                    mime="text/csv"
                )

            else:

                st.info("No predictions recorded yet.")

        except Exception:

            logger.exception("Error loading prediction history.")
            st.error("Unable to load prediction history.")

    else:

        st.info("No prediction history available yet.")


# ==================================================
# EXPERIMENT TRACKING PAGE
# ==================================================

elif page == "Experiment Tracking":

    st.title("Experiment Tracking")

    st.write(
        "View the model training details and experiment results."
    )

    if EXPERIMENT_PATH.exists():

        try:

            experiments = pd.read_csv(EXPERIMENT_PATH)

            st.subheader("Experiment Results")

            st.dataframe(
                experiments,
                use_container_width=True
            )

            if not experiments.empty:

                latest = experiments.iloc[-1]

                st.subheader("Final Model Details")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Model",
                        str(latest["Model"])
                    )

                    st.metric(
                        "Test Accuracy",
                        f"{float(latest['Test Accuracy']) * 100:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Cross-Validation F1 Score",
                        f"{float(latest['Cross Validation F1 Score']):.4f}"
                    )

                st.subheader("Best Hyperparameters")

                st.write(latest["Best Parameters"])

        except Exception:

            logger.exception(
                "Error loading experiment tracking data."
            )

            st.error("Unable to load experiment results.")

    else:

        st.info("No experiment records found.")


# ==================================================
# FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Credit Card Default Risk Prediction System"
)
