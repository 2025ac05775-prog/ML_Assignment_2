import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

# LOAD DATASET

df = pd.read_csv("data.csv")

print("-" * 70)
print("DATASET INFORMATION")
print("-" * 70)

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())


# CLEAN COLUMN NAMES


df.columns = df.columns.str.strip()


# CHECK TARGET COLUMN


target_column = "target"

if target_column not in df.columns:
    raise ValueError(
        f"Target column '{target_column}' was not found."
    )


# REMOVE TARGET LABEL FROM FEATURES


# target_label contains text labels such as malignant.
# We don't need it as a feature because 'target' already
# provides the numerical class.

columns_to_drop = [
    "target",
    "target_label"
]


# CREATE X AND y


X = df.drop(
    columns=columns_to_drop
)

y = df[target_column]


print("\nNumber of instances:", X.shape[0])
print("Number of features:", X.shape[1])

print("\nTarget distribution:")
print(y.value_counts())


# CHECK ASSIGNMENT REQUIREMENTS


if X.shape[0] < 500:

    raise ValueError(
        "Dataset must contain at least 500 instances."
    )


if X.shape[1] < 12:

    raise ValueError(
        "Dataset must contain at least 12 features."
    )


print("\nDataset satisfies assignment requirements.")


# CHECK MISSING VALUES

print("\nMissing values:")
print(X.isnull().sum().sum())


if X.isnull().sum().sum() > 0:

    print("\nMissing values detected.")

    X = X.fillna(
        X.median()
    )

    print("Missing values filled using median.")


# TRAIN-TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# CREATE MODEL DIRECTORY


os.makedirs(
    "model",
    exist_ok=True
)


# DEFINE FIVE REQUIRED MODELS


models = {

    "Logistic Regression":

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42
                )
            )
        ]),


    "Decision Tree":

        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),


    "kNN":

        Pipeline([
            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",
                KNeighborsClassifier(
                    n_neighbors=5
                )
            )
        ]),


    "Naive Bayes":

        GaussianNB(),


    "Random Forest":

        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42
        )
}


# TRAIN MODELS


results = []


for model_name, model in models.items():

    print("\n")
    print("-" * 70)
    print(f"MODEL: {model_name}")
    print("-" * 70)

    # TRAIN


    model.fit(
        X_train,
        y_train
    )

    # PREDICTION

    y_pred = model.predict(
        X_test
    )

    # PREDICT PROBABILITY


    y_prob = model.predict_proba(
        X_test
    )[:, 1]

    # CALCULATE METRICS


    accuracy = accuracy_score(
        y_test,
        y_pred
    )


    auc = roc_auc_score(
        y_test,
        y_prob
    )


    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )


    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )


    mcc = matthews_corrcoef(
        y_test,
        y_pred
    )
   
    # DISPLAY RESULTS
 
    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"AUC      : {auc:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"MCC      : {mcc:.4f}"
    )


    # STORE RESULTS
  

    results.append({

        "ML Model Name": model_name,

        "Accuracy": accuracy,

        "AUC": auc,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "MCC": mcc

    })

    # SAVE MODEL
    
    filename = (
        model_name
        .lower()
        .replace(" ", "_")
        .replace("-", "")
        + ".pkl"
    )


    joblib.dump(
        model,
        os.path.join(
            "model",
            filename
        )
    )


# CREATE COMPARISON TABLE


results_df = pd.DataFrame(
    results
)


print("\n\n")
print("-" * 90)
print("FINAL MODEL COMPARISON")
print("-" * 90)


print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# SAVE RESULTS


results_df.to_csv(
    "model_results.csv",
    index=False
)


# SAVE TEST DATA


test_data = X_test.copy()

test_data["target"] = y_test.values


test_data.to_csv(
    "test_data.csv",
    index=False
)


# IDENTIFY OVERALL WINNER


metric_columns = [
    "Accuracy",
    "AUC",
    "Precision",
    "Recall",
    "F1",
    "MCC"
]


results_df["Average Score"] = (
    results_df[metric_columns]
    .mean(axis=1)
)


winner = results_df.loc[
    results_df["Average Score"].idxmax(),
    "ML Model Name"
]


print("\n")
print("-" * 70)
print("OVERALL WINNER")
print("-" * 70)

print(
    f"\nBased on the average of the six evaluation metrics:"
)

print(
    f"\nOverall Winner: {winner}"
)


print("\n")
print("-" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("-" * 70)
print("\nGenerated files:")
print("1. model_results.csv")
print("2. test_data.csv")
print("3. model/logistic_regression.pkl")
print("4. model/decision_tree.pkl")
print("5. model/knn.pkl")
print("6. model/naive_bayes.pkl")
print("7. model/random_forest.pkl")