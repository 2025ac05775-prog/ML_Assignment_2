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
# 6. Data Preprocessing
The following preprocessing steps were performed:

The dataset was loaded from CSV.
Column names were stripped of unnecessary whitespace.
The target column was separated as the target variable.
The target and target_label columns were excluded from the feature matrix.
Missing values were checked.
The dataset contained no missing values.
The data was divided into training and testing sets.
An 80:20 train-test split was used.
Stratification was used to preserve the class distribution.
Feature scaling was applied where required by the model.

# 7. Machine Learning Models
### 1 Logistic Regression

Logistic Regression is a linear classification algorithm that estimates the probability of an observation belonging to a particular class.

In this project, feature scaling was applied before Logistic Regression.

### 2 Decision Tree Classifier

Decision Tree is a tree-based classification algorithm that makes predictions using a sequence of decision rules based on feature values.

The model can capture nonlinear relationships between features and the target.

### 3 K-Nearest Neighbor (KNN)

KNN classifies a new observation based on the classes of its nearest neighboring observations.
Feature scaling is important for KNN because the algorithm relies on distances between observations.

### 4 Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It assumes that the numerical features follow a Gaussian distribution within each class.

### 5 Random Forest

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It generally provides better robustness than an individual decision tree because multiple trees contribute to the final prediction.

# 8. Model Evaluation Metrics

The following six metrics were used to evaluate all models.

### Accuracy
Accuracy = Correct Predictions / Total Predictions

### AUC

AUC measures the ability of the classifier to distinguish between the two classes.

A higher AUC indicates better class discrimination.

### Precision

Precision measures the proportion of predicted positive observations that are actually positive.

Precision = TP / (TP + FP)

### Recall

Recall measures the proportion of actual positive observations correctly identified by the model.

Recall = TP / (TP + FN)

### F1 Score

F1 Score is the harmonic mean of Precision and Recall.

F1 = 2 × (Precision × Recall) / (Precision + Recall)


### Matthews Correlation Coefficient (MCC)

MCC measures the quality of binary classifications by considering true and false positives and negatives.

An MCC value closer to 1 indicates stronger classification performance.

# 9. Model Performance Comparison
The models were evaluated on the test dataset containing 114 observations.

| ML Model            | Accuracy |    AUC | Precision | Recall | F1 Score |    MCC |
| ------------------- | -------: | -----: | --------: | -----: | -------: | -----: |
| Logistic Regression |   0.9825 | 0.9954 |    0.9861 | 0.9861 |   0.9861 | 0.9623 |
| Decision Tree       |   0.9211 | 0.9163 |    0.9565 | 0.9167 |   0.9362 | 0.8341 |
| KNN                 |   0.9561 | 0.9788 |    0.9589 | 0.9722 |   0.9655 | 0.9054 |
| Naive Bayes         |   0.9386 | 0.9878 |    0.9452 | 0.9583 |   0.9517 | 0.8676 |
| Random Forest       |   0.9561 | 0.9931 |    0.9589 | 0.9722 |   0.9655 | 0.9054 |

# 10. Overall Winner

The overall winner was determined using the average of the six evaluation metrics:

Accuracy
AUC
Precision
Recall
F1 Score
MCC

The overall winner is:

Logistic Regression

Logistic Regression achieved the highest overall performance.

Its average performance across the six metrics was approximately:

0.9831

This was higher than the corresponding average performance of the other models.

Therefore, Logistic Regression was selected as the best-performing model for this experiment.

### 11. Best Model
Logistic Regression

Accuracy - 0.9825
AUC	- 0.9954
Precision - 0.9861
Recall - 0.9861
F1 Score - 0.9861
MCC - 0.9623

The model achieved an accuracy of approximately 98.25% on the test dataset.

### 12. Streamlit Application

An interactive Streamlit application was developed for testing the trained classification models.

The application allows the user to:

Upload a CSV test dataset.
Select a machine learning model.
Generate predictions.
Calculate evaluation metrics.
Display the confusion matrix.
Display the classification report.
View individual prediction results.
Download the prediction results as a CSV file.

### Available Models

The Streamlit application provides the following model choices:

Logistic Regression
Decision Tree
K-Nearest Neighbor
Naive Bayes
Random Forest