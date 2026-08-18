import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

# PAGE CONFIGURATION


st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺",
    layout="wide"
)

# TITLE

st.title(" Breast Cancer Classification")
st.write(
    "This application evaluates different ML models"
    " on the Breast Cancer dataset."
)

st.info( "Upload a CSV test dataset, select a classification model, "
    "and view the model performance."
)


# TARGET COLUMN


target_column = "target"

# MODEL DIRECTORY


MODEL_DIR = "model"

# Models created by train_model.py
model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "K-Nearest Neighbor": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl"
}

# SIDEBAR

st.sidebar.header("⚙️ Model Configuration")

selected_model = st.sidebar.selectbox(
    "Select Machine Learning Model",
    list(model_files.keys())
)

st.sidebar.write("### Selected Model")
st.sidebar.write(selected_model)

# LOAD MODEL


model_path = os.path.join(
    MODEL_DIR,
    model_files[selected_model]
)

if not os.path.exists(model_path):

    st.error(
        f"Model file not found:\n\n{model_path}\n\n"
        "Please run train_model.py first."
    )

    st.stop()

try:
    model = joblib.load(model_path)

except Exception as e:

    st.error(f"Error loading model: {e}")

    st.stop()

#  FILE UPLOAD


st.header(" Upload Test Data")

uploaded_file = st.file_uploader(
    "Upload your test CSV file",
    type=["csv"]
)

# PROCESS UPLOADED DATA


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        # Remove unwanted whitespace from column names
        df.columns = df.columns.str.strip()

        st.success("CSV file uploaded successfully!")

        # DISPLAY DATASET INFORMATION
      
        st.subheader(" Uploaded Dataset")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Number of Rows",
                df.shape[0]
            )

        with col2:
            st.metric(
                "Number of Columns",
                df.shape[1]
            )

        with col3:
            st.metric(
                "Selected Model",
                selected_model
            )

        # Display first few rows
        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # CHECK TARGET COLUMN
        

        if target_column not in df.columns:

            st.error(
                f"The uploaded CSV must contain the "
                f"'{target_column}' column."
            )

            st.write("Available columns:")

            st.write(list(df.columns))

            st.stop()


        # PREPARE FEATURES AND TARGET


        # Remove target and target_label from input features
        drop_columns = [
            target_column,
            "target_label"
        ]

        X = df.drop(
            columns=[
                col for col in drop_columns
                if col in df.columns
            ]
        )

        y = df[target_column]


        # CHECK FEATURES
 

        # Remove any accidental non-numeric columns
        non_numeric_columns = X.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        if len(non_numeric_columns) > 0:

            st.warning(
                "The following non-numeric columns were found "
                "and will be removed:"
            )

            st.write(non_numeric_columns)

            X = X.drop(
                columns=non_numeric_columns
            )

   
        # HANDLE MISSING VALUES
  

        if X.isnull().sum().sum() > 0:

            st.warning(
                "Missing values were found. "
                "They will be replaced with the median."
            )

            X = X.fillna(
                X.median(numeric_only=True)
            )

        # PREDICTION
       

        try:

            predictions = model.predict(X)

        except Exception as e:

            st.error(
                "Prediction failed. "
                "Please make sure the uploaded CSV has "
                "the same feature columns as the training data."
            )

            st.exception(e)

            st.stop()

        # MODEL EVALUATION
    

        st.header("Model Performance")

        # Accuracy
        accuracy = accuracy_score(
            y,
            predictions
        )

        # Precision
        precision = precision_score(
            y,
            predictions,
            zero_division=0
        )

        # Recall
        recall = recall_score(
            y,
            predictions,
            zero_division=0
        )

        # F1 Score
        f1 = f1_score(
            y,
            predictions,
            zero_division=0
        )

        # MCC
        mcc = matthews_corrcoef(
            y,
            predictions
        )

        #AUC
    

        try:

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(X)[:, 1]

                auc = roc_auc_score(
                    y,
                    probabilities
                )

            elif hasattr(model, "decision_function"):

                decision_scores = model.decision_function(X)

                auc = roc_auc_score(
                    y,
                    decision_scores
                )

            else:

                auc = roc_auc_score(
                    y,
                    predictions
                )

        except Exception:

            auc = 0.0

        #DISPLAY METRICS
     

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "Accuracy",
                f"{accuracy:.4f}"
            )

        with metric2:

            st.metric(
                "AUC Score",
                f"{auc:.4f}"
            )

        with metric3:

            st.metric(
                "Precision",
                f"{precision:.4f}"
            )

        metric4, metric5, metric6 = st.columns(3)

        with metric4:

            st.metric(
                "Recall",
                f"{recall:.4f}"
            )

        with metric5:

            st.metric(
                "F1 Score",
                f"{f1:.4f}"
            )

        with metric6:

            st.metric(
                "MCC",
                f"{mcc:.4f}"
            )

        # CONFUSION MATRIX


        st.header("Confusion Matrix")

        cm = confusion_matrix(
            y,
            predictions
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        # ========================================================
        # CLASSIFICATION REPORT
        # ========================================================

        st.header("📋 Classification Report")

        report = classification_report(
            y,
            predictions,
            zero_division=0
        )

        st.text(report)

        #  PREDICTION RESULTS
     

        st.header("Prediction Results")

        results_df = df.copy()

        results_df["Predicted"] = predictions

        results_df["Correct"] = (
            results_df[target_column]
            == results_df["Predicted"]
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )

        # DOWNLOAD RESULTS
   

        csv_results = results_df.to_csv(
            index=False
        )

        st.download_button(
            label=" Download Prediction Results",
            data=csv_results,
            file_name="prediction_results.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(
            "An error occurred while processing the file."
        )

        st.exception(e)

# NO FILE UPLOADED


else:

    st.warning(
        "Please upload a CSV test file to evaluate the model."
    )

# FOOTER


st.markdown("---")

st.caption(
    "Machine Learning Assignment-2 | "
    "Breast Cancer Classification"
)