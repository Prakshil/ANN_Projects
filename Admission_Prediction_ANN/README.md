# Graduate Admission Prediction with ANN

## 1. Introduction
This project predicts the probability of a student being admitted to graduate school based on academic profile features. We treat this as a regression problem where the target is a continuous value in [0, 1]. An Artificial Neural Network (ANN) is used to learn nonlinear interactions between scores, ratings, and research experience that a linear model might miss.

Why ANN here:
- The relationship between inputs (scores, ratings) and the final admit chance is not strictly linear.
- ANN can capture interactions like "high GRE plus strong CGPA" leading to different outcomes than either feature alone.

Real-world applications:
- Decision support for applicants and admissions offices
- Scenario analysis for how improving a score affects admit probability
- Academic counseling and goal setting

## 2. Dataset Understanding
**Dataset:** Admission_Predict.csv

**Features (inputs):**
- Serial No. (identifier, not predictive)
- GRE Score (0 to 340)
- TOEFL Score (0 to 120)
- University Rating (1 to 5)
- SOP (Statement of Purpose strength, 1 to 5)
- LOR (Letter of Recommendation strength, 1 to 5)
- CGPA (0 to 10)
- Research (0/1)

**Target:**
- Chance of Admit (continuous, 0 to 1)

**Data types:**
- Mostly numeric (integer or float)
- One binary feature (Research)

**Basic insights:**
- Ranges are known for GRE and TOEFL, which makes Min-Max scaling a natural fit.
- The target is a probability-like value; regression loss is appropriate.

**Potential issues:**
- Identifier column should be dropped to avoid leakage.
- Check for missing values and duplicates (the notebook does this).
- If the target distribution is skewed, consider robust metrics beyond MSE.

## 3. Data Preprocessing
### Normalization / Standardization
Neural networks are sensitive to feature scales because gradient descent updates are proportional to feature magnitudes. If CGPA is around 9 and GRE is around 320, the GRE feature can dominate learning unless we scale.

**Min-Max Normalization:**
$$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$
This rescales features to [0, 1]. It is ideal when we know realistic min and max values (GRE, TOEFL).

**Standardization (Z-score):**
$$z = \frac{x - \mu}{\sigma}$$
This rescales to zero mean and unit variance. It is preferred when min/max are unknown or when outliers are less of a concern.

**Used here:** Min-Max scaling. Because the score ranges are well-defined, Min-Max makes each feature contribute comparably to gradients.

### Train-Test Split
We split data into train and test sets to evaluate generalization. Without this, the model could overfit and appear unrealistically strong on the data it already saw.

Overfitting means the model learns noise or idiosyncrasies, leading to poor performance on new applicants. A hold-out test set approximates real-world deployment.

## 4. Artificial Neural Network (Core Section)
### Neuron Intuition
A neuron computes a weighted sum of inputs plus a bias, then passes it through a nonlinear activation:

$$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$$
$$a = f(z)$$

The activation $f$ introduces nonlinearity so the network can learn complex patterns.

### Activation Functions
- **ReLU:** $f(z) = \max(0, z)$
  - Fast, avoids saturation for positive values
  - Helps gradient flow in deep networks
- **Linear (output layer):** For regression, we want unbounded continuous output, so a linear activation is used.

### Loss Function
For regression, **Mean Squared Error (MSE)** is common:
$$L = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
It penalizes larger errors more strongly and provides smooth gradients.

### Backpropagation (Conceptual)
Backpropagation computes how much each weight contributed to the error using the chain rule, then updates weights in the direction that reduces loss. Gradient descent iteratively nudges parameters toward lower loss.

## 5. Model Architecture
The model uses:
- Input layer of size 7 (the selected features)
- Two hidden layers with 7 neurons each and ReLU activation
- A linear output for regression

Why this size:
- Small dataset size favors a compact network to reduce overfitting.
- Hidden layers with similar size to input create a balanced capacity.

Trade-offs:
- Too few units: underfitting
- Too many units: overfitting and unstable training

## 6. Dropout (Very Important)
Dropout randomly deactivates neurons during training, forcing the network to learn redundant, robust features.

Mathematically, each neuron output is multiplied by a Bernoulli random variable $r \sim \text{Bernoulli}(p)$.

When to use:
- Useful if training loss is low but validation loss is high
- Common in larger networks or when data is limited

Not used in this notebook, but it is a key regularization option for future improvement.

## 7. Optimizers
**Adam** combines momentum and adaptive learning rates. It is usually a strong default because it converges faster than vanilla SGD for many tabular problems.

Learning rate controls step size: too large can diverge, too small can be slow.

## 8. Model Training
Key hyperparameters:
- Epochs: number of full passes through the training data
- Validation split: portion of training data used for validation

Training monitors loss on both train and validation sets to diagnose overfitting.

## 9. Hyperparameter Tuning (If Used)
Not used here, but Keras Tuner or manual search could explore:
- Number of layers and units
- Activation functions
- Learning rate

## 10. Evaluation
The model uses R2 score and loss curves.
- **R2:** proportion of variance explained by the model
- **Loss curves:** divergence between train and validation indicates overfitting

## 11. Results and Insights
- The network learns a smooth mapping from academic profile to admit chance.
- Validation loss trend indicates how well the model generalizes.

Potential improvements:
- Dropout or L2 regularization
- Alternative feature engineering (interaction terms)

## 12. Alternative Approaches
- **Linear Regression:** simple and interpretable, but limited for nonlinear interactions
- **Random Forest / Gradient Boosting:** strong for tabular data, may outperform small ANNs
- **SVR:** handles nonlinear patterns but can be slow on large datasets

ANN is chosen for its flexibility and to illustrate neural learning foundations.

## 13. How to Run
1. Install dependencies:
   - `pip install numpy pandas scikit-learn tensorflow matplotlib seaborn`
2. Open [Graduate_admission_ANN.ipynb](Graduate_admission_ANN.ipynb)
3. Run cells in order to reproduce training and evaluation
