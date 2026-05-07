# Iris Species Classification with ANN

## 1. Introduction
This project classifies iris flowers into three species using four measured features. The notebook shows a baseline Perceptron and then a small ANN to learn nonlinear decision boundaries.

Why ANN here:
- The three-class structure benefits from nonlinear separations
- ANN provides a compact demonstration of multi-class classification

Real-world applications:
- Botanical classification
- Demonstrating model evaluation and multiclass metrics

## 2. Dataset Understanding
**Dataset:** Iris (loaded via seaborn)

**Features (inputs):**
- sepal_length
- sepal_width
- petal_length
- petal_width

**Target:**
- species (setosa, versicolor, virginica)

**Data types:**
- Numeric features, categorical target

**Basic insights:**
- Pairplot shows separability (setosa is well separated)
- Balanced class counts (roughly 50 per class)

**Potential issues:**
- Scaling is still important even with small ranges
- Avoid data leakage when scaling (fit on train only)

## 3. Data Preprocessing
### Normalization / Standardization
**Standardization:**
$$z = \frac{x - \mu}{\sigma}$$
Used because feature ranges differ (petal length can be much larger than sepal width).

### Train-Test Split
A stratified split preserves class proportions and provides a fair evaluation.

## 4. Artificial Neural Network (Core Section)
### Neuron Intuition
$$z = w_1 x_1 + \dots + w_n x_n + b$$
$$a = f(z)$$

### Activation Functions
- **ReLU** in hidden layers for nonlinear feature learning
- **Softmax** in output layer for multi-class probabilities

### Loss Function
**Categorical Crossentropy:**
$$L = -\sum_{k=1}^{K} y_k \log(\hat{y}_k)$$

### Backpropagation
Gradient descent updates weights using error signals from all classes.

## 5. Model Architecture
- Input size 4
- Hidden layers: 16 and 8 units (ReLU)
- Output size 3 (softmax)

Trade-offs:
- Larger networks may overfit a small dataset
- Smaller networks may underfit nonlinearity

## 6. Dropout (Very Important)
Dropout can prevent overfitting on small datasets, but with only 150 samples it must be used carefully. Not used in this notebook, but an option for future tuning.

## 7. Optimizers
Adam is used for stable training and fast convergence.

## 8. Model Training
- Epochs and batch size balance convergence speed and stability
- Validation split estimates generalization

## 9. Hyperparameter Tuning (If Used)
Possible tuning targets:
- Hidden layer sizes
- Learning rate
- Dropout rate

## 10. Evaluation
- Accuracy and classification report provide per-class insight
- Confusion matrix shows which species are confused

## 11. Results and Insights
- The ANN should achieve high accuracy due to clear class structure
- Pairplot and feature scaling explain why separability is strong

## 12. Alternative Approaches
- **Logistic Regression (multinomial):** simple baseline
- **SVM:** strong for small datasets with clear margins
- **Decision Trees:** interpretable but can overfit

## 13. How to Run
1. Install dependencies:
   - `pip install numpy pandas scikit-learn tensorflow seaborn matplotlib`
2. Open [ANN_Iris.ipynb](ANN_Iris.ipynb)
3. Run cells in order to train and evaluate the model
