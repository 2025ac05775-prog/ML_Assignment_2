# Machine Learning Assignment-2
## Breast Cancer Classification Using Machine Learning

---

## 1. Project Overview

This project implements and compares multiple machine learning classification algorithms for predicting the class of breast cancer cases.

The objective is to train different classification models, evaluate their performance using multiple evaluation metrics, compare their results, and provide an interactive Streamlit application for testing the trained models on new CSV data.

The following machine learning models have been implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor (KNN) Classifier
4. Gaussian Naive Bayes
5. Random Forest Classifier

The models are evaluated using:

- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

# 2. Problem Statement

Breast cancer classification is a binary classification problem in which machine learning models are used to classify observations into two classes based on numerical measurements obtained from breast cancer diagnostic data.

The objective of this project is to:

- Prepare and analyze the dataset.
- Train multiple classification algorithms.
- Evaluate each model using standard classification metrics.
- Compare the performance of the models.
- Identify the best-performing model.
- Develop an interactive Streamlit application for model evaluation.
- Provide test data that can be uploaded to the application.

---

# 3. Dataset Description

The dataset used in this project is the Breast Cancer Wisconsin Diagnostic dataset.

The dataset contains numerical measurements related to characteristics of breast cell nuclei.

### Dataset Size

Number of instances - 569 
Number of features - 30 
Total columns - 32 
Training samples - 455 
Testing samples - 114 
Missing values - 0 
Number of classes - 2 

The dataset satisfies the assignment requirement of having at least 500 instances and at least 12 features.


# 4. Dataset Features

The dataset contains 30 numerical input features.

### Mean Features

- mean radius
- mean texture
- mean perimeter
- mean area
- mean smoothness
- mean compactness
- mean concavity
- mean concave points
- mean symmetry
- mean fractal dimension

### Error Features

- radius error
- texture error
- perimeter error
- area error
- smoothness error
- compactness error
- concavity error
- concave points error
- symmetry error
- fractal dimension error

### Worst Features

- worst radius
- worst texture
- worst perimeter
- worst area
- worst smoothness
- worst compactness
- worst concavity
- worst concave points
- worst symmetry
- worst fractal dimension



# 5. Target Variable

The target variable used for classification is:
target

#