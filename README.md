# AI-ML Assignment 2 — Regression, Classification, Clustering & Neural Networks

Python implementations (without comment lines) and captured outputs for all questions.

## Files & Outputs

| Question | Script | Console Output | Plot |
| :--- | :--- | :--- | :--- |
| Q1: Locally Weighted Regression (LWR) | [q1_lwr.py](q1_lwr.py) | [q1_lwr_output.txt](outputs/q1_lwr_output.txt) | [q1_lwr_plot.png](outputs/q1_lwr_plot.png) |
| Q2 Part A: Linear Regression (Boston Housing) | [q2a_linear_regression.py](q2a_linear_regression.py) | [q2a_linear_regression_output.txt](outputs/q2a_linear_regression_output.txt) | [q2a_linear_regression_plot.png](outputs/q2a_linear_regression_plot.png) |
| Q2 Part B: Polynomial Regression (Auto MPG) | [q2b_polynomial_regression.py](q2b_polynomial_regression.py) | [q2b_polynomial_regression_output.txt](outputs/q2b_polynomial_regression_output.txt) | [q2b_polynomial_regression_plot.png](outputs/q2b_polynomial_regression_plot.png) |
| Q3: Decision Tree Classifier (Breast Cancer) | [q3_decision_tree.py](q3_decision_tree.py) | [q3_decision_tree_output.txt](outputs/q3_decision_tree_output.txt) | [q3_decision_tree_plot.png](outputs/q3_decision_tree_plot.png) |
| Q4: Naive Bayes Classifier (Olivetti Faces) | [q4_naive_bayes.py](q4_naive_bayes.py) | [q4_naive_bayes_output.txt](outputs/q4_naive_bayes_output.txt) | [q4_naive_bayes_plot.png](outputs/q4_naive_bayes_plot.png) |
| Q5: K-Means Clustering (Breast Cancer) | [q5_kmeans.py](q5_kmeans.py) | [q5_kmeans_output.txt](outputs/q5_kmeans_output.txt) | [q5_kmeans_plot.png](outputs/q5_kmeans_plot.png) |
| Q6: Word Embeddings via Skip-Gram NN | [q6_word_embeddings.py](q6_word_embeddings.py) | [q6_word_embeddings_output.txt](outputs/q6_word_embeddings_output.txt) | [q6_word_embeddings_plot.png](outputs/q6_word_embeddings_plot.png) |

---

## Q1. Locally Weighted Regression (LWR)

```text
Locally Weighted Regression (Diabetes BMI vs Target)
Dataset shape: (442, 11)

Predictions at selected normalized BMI points:
tau = 0.03 | MSE =  3723.47 | Samples: 0.1 -> 93.97, 0.3 -> 137.65, 0.5 -> 183.62, 0.7 -> 242.86, 0.9 -> 270.82
tau = 0.1  | MSE =  3842.89 | Samples: 0.1 -> 95.18, 0.3 -> 139.66, 0.5 -> 189.94, 0.7 -> 244.95, 0.9 -> 289.36
tau = 0.3  | MSE =  3888.70 | Samples: 0.1 -> 91.31, 0.3 -> 140.46, 0.5 -> 190.57, 0.7 -> 240.69, 0.9 -> 290.75
tau = 0.8  | MSE =  3890.30 | Samples: 0.1 -> 91.17, 0.3 -> 140.67, 0.5 -> 190.32, 0.7 -> 240.09, 0.9 -> 289.92

Bandwidth (tau) Analysis:
- Very small tau (e.g., 0.03) gives high weight only to immediate neighbors, producing a wiggly curve with lower training error (risk of overfitting).
- Moderate tau (e.g., 0.1 - 0.3) captures smooth local trends while balancing bias and variance.
- Large tau (e.g., 0.8) assigns broad weights across the dataset, smoothing the curve toward global linear regression (higher bias).
```

![Q1 Locally Weighted Regression](outputs/q1_lwr_plot.png)

---

## Q2 Part A. Linear Regression (Boston Housing)

```text
Boston Housing Dataset
Shape after preprocessing: (506, 14)
Missing values:
{'crim': 0, 'zn': 0, 'indus': 0, 'chas': 0, 'nox': 0, 'rm': 0, 'age': 0, 'dis': 0, 'rad': 0, 'tax': 0, 'ptratio': 0, 'b': 0, 'lstat': 0, 'medv': 0}

Feature correlations with medv:
lstat     -0.7377
rm         0.6954
ptratio   -0.5078
indus     -0.4837
tax       -0.4685
nox       -0.4273
crim      -0.3883
rad       -0.3816
age       -0.3770
zn         0.3604
b          0.3335
dis        0.2499
chas       0.1753
Name: medv, dtype: float64

Linear Regression Evaluation Metrics:
MAE  : 3.1891
MSE  : 24.2911
RMSE : 4.9286
R2   : 0.6688

Sample Predictions:
 Actual  Predicted
   23.6      29.00
   32.4      36.03
   13.6      14.82
   22.8      25.03
   16.1      18.77
   20.0      23.25
   17.8      17.66
   14.0      14.34
   19.6      23.01
   16.8      20.63
```

![Q2a Linear Regression](outputs/q2a_linear_regression_plot.png)

---

## Q2 Part B. Polynomial Regression (Auto MPG)

```text
Auto MPG Dataset
Initial shape: (398, 9)
Missing values before handling:
mpg             0
cylinders       0
displacement    0
horsepower      6
weight          0
acceleration    0
model_year      0
origin          0
name            0
dtype: int64

Multi-Feature Polynomial Regression Comparison:
 Degree      MAE      MSE       R2
      1 2.466781 9.440068 0.824425
      2 1.922831 6.964236 0.870472
      3 2.010018 8.933125 0.833853

Sample Predictions:
 Actual_MPG  Deg1_Pred  Deg2_Pred  Deg3_Pred
       33.0      31.53      32.56      31.42
       28.0      30.71      32.10      30.25
       19.0      21.76      18.86      20.29
       13.0      17.00      15.27      15.90
       14.0      12.61      13.23      13.77
       27.0      26.22      25.56      26.49
       24.0      28.91      28.10      26.31
       13.0       9.21      11.83      11.32
```

![Q2b Polynomial Regression](outputs/q2b_polynomial_regression_plot.png)

---

## Q3. Decision Tree Classification (Breast Cancer)

```text
Breast Cancer Dataset Exploration
Dataset shape: (569, 30)
Number of features: 30
Target classes: ['malignant', 'benign']
Class distribution:
target
benign       357
malignant    212
Name: count, dtype: int64

Decision Tree Evaluation:
Accuracy: 0.9386

Confusion Matrix:
[[39  3]
 [ 4 68]]

Classification Report:
              precision    recall  f1-score   support

   malignant       0.91      0.93      0.92        42
      benign       0.96      0.94      0.95        72

    accuracy                           0.94       114
   macro avg       0.93      0.94      0.93       114
weighted avg       0.94      0.94      0.94       114

New Sample Classification (using mean feature values):
Predicted Class Index : 1
Predicted Class Name  : benign
Class Probabilities   : {'malignant': 0.1818, 'benign': 0.8182}
```

![Q3 Decision Tree](outputs/q3_decision_tree_plot.png)

---

## Q4. Naive Bayes Classification (Olivetti Faces)

```text
Olivetti Faces Dataset
Image tensor shape : (400, 64, 64)
Flattened data shape: (400, 4096)
Number of classes  : 40

Naive Bayes Classification Accuracy: 0.9125 (91.25%)

Sample Test Predictions (first 10):
Sample  1 -> Actual:  1, Predicted:  3
Sample  2 -> Actual: 35, Predicted: 35
Sample  3 -> Actual: 18, Predicted: 18
Sample  4 -> Actual: 16, Predicted: 16
Sample  5 -> Actual: 39, Predicted: 39
Sample  6 -> Actual: 23, Predicted: 23
Sample  7 -> Actual: 32, Predicted: 32
Sample  8 -> Actual: 19, Predicted: 19
Sample  9 -> Actual:  3, Predicted:  3
Sample 10 -> Actual: 34, Predicted: 34
```

![Q4 Naive Bayes](outputs/q4_naive_bayes_plot.png)

---

## Q5. K-Means Clustering (Wisconsin Breast Cancer)

```text
Wisconsin Breast Cancer Dataset - K-Means Clustering
Dataset shape: (569, 30)
Missing values: 0

Cluster Centroids (first 6 features in original scale):
           mean radius  mean texture  ...  mean smoothness  mean compactness
Cluster 0      12.4267       18.2624  ...           0.0920            0.0766
Cluster 1      17.4145       21.2753  ...           0.1048            0.1580

[2 rows x 6 columns]

Cluster vs Actual Diagnosis Crosstab:
K-Means Cluster     0    1
Actual Diagnosis          
benign            339   18
malignant          36  176

Clustering Performance Analysis:
Silhouette Score         : 0.3434
Adjusted Rand Index (ARI): 0.6536
Normalized Mutual Info   : 0.5324
Homogeneity              : 0.5249
Completeness             : 0.5401
Aligned Cluster Accuracy : 0.9051 (90.51%)
```

![Q5 K-Means Clustering](outputs/q5_kmeans_plot.png)

---

## Q6. Word Embedding Generation Using Neural Networks (Skip-Gram)

```text
Word Embedding Generation (Skip-Gram Neural Network)
Documents count : 14
Vocabulary size : 86
Training pairs  : 368

Epoch   1/400 | Loss: 4.5305
Epoch 100/400 | Loss: 1.9225
Epoch 200/400 | Loss: 1.9101
Epoch 300/400 | Loss: 1.9059
Epoch 400/400 | Loss: 1.9042

Generated Word Embedding Vectors (first 8 dimensions shown):
learning    : [-0.5946  0.2163 -0.5656 -0.6477 -0.1797  0.4806 -0.1124 -0.0231]
neural      : [-0.3681 -0.6872  1.1071 -0.9747 -0.3595  1.5212 -0.1935  0.2739]
regression  : [ 0.182   0.0432 -1.0868 -0.2126  0.775   0.5593  0.2673 -0.2685]
clustering  : [ 0.406  -0.7893  0.0513  0.5499  0.4527 -1.6445  0.1852  1.0907]
data        : [ 0.0138 -1.2871 -0.2483 -0.0498  0.8966 -1.1276 -0.0747 -0.1417]
word        : [ 0.1646  0.7386 -0.2603 -0.2098 -1.4195  0.6416  1.7467 -0.2552]

Most Similar Words (Cosine Similarity):
learning     -> visualization (0.648), patterns (0.541), libraries (0.518), clusters (0.468)
neural       -> weights (0.571), surrounding (0.510), dense (0.433), networks (0.386)
regression   -> classification (0.595), polynomial (0.572), supervised (0.570), linear (0.562)
data         -> cluster (0.463), support (0.440), models (0.440), hidden (0.419)
```

![Q6 Word Embeddings](outputs/q6_word_embeddings_plot.png)
