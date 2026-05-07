# Artificial Neural Network (ANN) Projects

This repository contains a collection of mini-projects demonstrating the application of Artificial Neural Networks (ANNs) to various machine learning problems, ranging from regression to multi-class classification. Each project is contained within its own folder and includes the necessary dataset, a Jupyter Notebook with the implementation, and a specific README explaining the concepts and methodology.

## Projects Overview

### 1. Graduate Admission Prediction
- **Folder:** [`Admission_Prediction_ANN`](./Admission_Prediction_ANN/)
- **Task:** Regression
- **Description:** Predicts the probability of a student being admitted to graduate school based on their academic profile (GRE, TOEFL, CGPA, University Rating, etc.). This project demonstrates how to use an ANN for regression tasks to predict a continuous value (chance of admit in the range `[0, 1]`) and highlights the use of Min-Max scaling.

### 2. Customer Churn Prediction
- **Folder:** [`customer_churn`](./customer_churn/)
- **Task:** Binary Classification
- **Description:** Predicts whether a bank customer will exit (churn) based on demographic and account features like Credit Score, Geography, Gender, Balance, and Tenure. This project demonstrates how to handle mixed numeric and categorical data, apply one-hot encoding, and use standardization to prepare the data for a binary classification neural network.

### 3. Iris Species Classification
- **Folder:** [`Iris_ANN`](./Iris_ANN/)
- **Task:** Multi-class Classification
- **Description:** Classifies Iris flowers into three distinct species (Setosa, Versicolor, Virginica) based on four measurable features (sepal and petal dimensions). It serves as a great starting point for understanding how a multi-layer perceptron models nonlinear decision boundaries and correctly maps inputs to one of several distinct output categories.

## Prerequisites

To run these notebooks locally, you will need Python installed along with the following primary libraries:
- `tensorflow` or `keras`
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib` / `seaborn`

You can generally install the required packages using pip:
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
```

## How to use this repository
Feel free to clone this repository and explore each directory. 
- Start with the **Iris_ANN** project to get a fundamental understanding of multi-class classification using ANNs.
- Move on to **Customer Churn Prediction** to understand categorical encoding and binary classification.
- Finally, explore **Admission Prediction** to see how ANNs can be adapted for regression problems.

Every notebook contains step-by-step instructional markdown cells with headings, concept explanations, and expected outcomes to guide you through the data preprocessing, model building, and evaluation phases.
