# Customer Churn Prediction with ANN

## 1. Introduction
This project predicts whether a bank customer will churn (exit) based on demographic and account features. It is a binary classification task. An ANN is used to capture nonlinear interactions between credit score, tenure, balance, and categorical factors like geography and gender.

Why ANN here:
- Mixed numeric and categorical features often interact in nonlinear ways
- ANN can learn flexible decision boundaries beyond logistic regression

Real-world applications:
- Targeted retention campaigns
- Risk management and customer lifetime value planning
- Personalized offers for high-risk segments

## 2. Dataset Understanding
**Dataset:** Churn_Modelling.csv

**Features (inputs):**
- RowNumber, CustomerId, Surname (identifiers, not predictive)
- CreditScore
- Geography (France, Spain, Germany)
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

**Target:**
- Exited (0 = stay, 1 = churn)

**Data types:**
- Numeric + categorical

**Basic insights:**
- Categorical features require encoding (one-hot)
- Numeric features are on different scales (e.g., balance vs age)

**Potential issues:**
- Class imbalance is common in churn datasets
- Identifier columns should be removed to avoid leakage
- Scaling is critical for stable ANN training

## 3. Data Preprocessing
### Normalization / Standardization
For ANNs, scaling keeps gradients balanced so one feature does not dominate learning.

**Standardization (Z-score):**
$$z = \frac{x - \mu}{\sigma}$$
Used when min/max are unknown or when outliers exist.

**Min-Max Normalization:**
$$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$

**Used here:** Standardization, because numeric features vary widely and do not share known bounds.

### Train-Test Split
A separate test set estimates real-world performance and reveals overfitting.

## 4. Artificial Neural Network (Core Section)
### Neuron Intuition
$$z = w_1 x_1 + \dots + w_n x_n + b$$
$$a = f(z)$$

### Activation Functions
- **Sigmoid:** $f(z) = \frac{1}{1 + e^{-z}}$
  - Outputs probabilities in (0, 1)
  - Suitable for binary classification output layer
- **Hidden layers:** Sigmoid is used here; ReLU is often faster and more stable

### Loss Function
**Binary Crossentropy:**
$$L = -\frac{1}{n} \sum (y \log \hat{y} + (1-y) \log (1-\hat{y}))$$
This measures how close predicted probabilities are to the true labels.

### Backpropagation
Gradients are computed for each weight and updated by the optimizer to reduce loss.

## 5. Model Architecture
- Input layer matches the encoded feature count
- Two hidden layers with 11 units
- Sigmoid output for churn probability

Trade-offs:
- More units can capture richer patterns but risk overfitting
- Too few units may underfit complex feature interactions

## 6. Dropout (Very Important)
Dropout randomly deactivates neurons during training to improve generalization. It is not used in the notebook but is a recommended extension if validation accuracy lags behind training accuracy.

## 7. Optimizers
**Adam** adapts learning rates per parameter and converges quickly on tabular data.

## 8. Model Training
- Epochs and batch size control learning dynamics
- Validation split enables early detection of overfitting

## 9. Hyperparameter Tuning (If Used)
Possible tuning targets:
- Hidden layer sizes
- Activation functions (ReLU vs sigmoid)
- Learning rate

## 10. Evaluation
- **Accuracy** measures overall correct predictions
- For imbalanced data, precision/recall and ROC-AUC are also recommended

## 11. Results and Insights
- The model learns a probability of churn
- Monitoring training vs validation curves reveals overfitting trends

Potential improvements:
- Class weighting for imbalance
- Threshold tuning for business costs

## 12. Alternative Approaches
- **Logistic Regression:** fast and interpretable baseline
- **Tree Models (XGBoost):** often strong on tabular churn data
- **SVM:** can handle nonlinear boundaries but less scalable

ANN is chosen to demonstrate neural workflows and nonlinear modeling.

## 13. How to Run
1. Install dependencies:
   - `pip install numpy pandas scikit-learn tensorflow matplotlib`
2. Open [Customer_ChurnPrediction_ANN.ipynb](Customer_ChurnPrediction_ANN.ipynb)
3. Run cells in order to train and evaluate the model
