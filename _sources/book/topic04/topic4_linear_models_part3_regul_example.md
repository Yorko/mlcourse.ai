---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(topic04_part3)=


# Topic 4. Linear Classification and Regression
## Part 3. An Illustrative Example of Logistic Regression Regularization


```{figure} /_static/img/ods_stickers.jpg
```

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Nerses Bagiyan](https://www.linkedin.com/in/nersesbagiyan/), [Yulia Klimushina](https://www.linkedin.com/in/yuliya-klimushina-7168a9139), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

## Article outline

```{contents}
```

A model that is linear in its weights can still have a nonlinear decision boundary in the original features. Polynomial features make this possible.

Let's see how regularization affects the quality of classification on a dataset on microchip testing from Andrew Ng's course on machine learning. We will use logistic regression with polynomial features and vary the regularization parameter $C$. First, we will see how regularization affects the decision boundary of the classifier and look for signs of underfitting and overfitting. Then, we will choose $C$ by grid search with cross-validation.


```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures

```

Let's load the data using `read_csv` from the `pandas` library. In this dataset on 118 microchips (objects), there are results for two tests of quality control (two numerical variables) and information whether the microchip went into production. The two test results are on similar scales but are not centered: their means are about 0.055 and 0.183, respectively.


```{code-cell} ipython3
# Use the repository copy when running from the topic directory.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "microchip_tests.txt").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
# loading data
data = pd.read_csv(
    DATA_PATH + "microchip_tests.txt",
    header=None,
    names=("test1", "test2", "released")
)
# getting some info about dataframe
data.info()
```

Let's inspect the first and last 5 rows.


```{code-cell} ipython3
data.head(5)
```


```{code-cell} ipython3
data.tail(5)
```

Now we should save the training set and the target class labels in separate NumPy arrays.


```{code-cell} ipython3
X = data.iloc[:, :2].values
y = data.iloc[:, 2].values
```

As an intermediate step, we can plot the data. Orange points correspond to defective chips, blue to normal ones.


```{code-cell} ipython3
plt.scatter(X[y == 1, 0], X[y == 1, 1], c="blue", label="Released")
plt.scatter(X[y == 0, 0], X[y == 0, 1], c="orange", label="Faulty")
plt.xlabel("Test 1")
plt.ylabel("Test 2")
plt.title("Microchip test results")
plt.legend();
```

Let's define a function to display the separating curve of the classifier.


```{code-cell} ipython3
def plot_boundary(clf, X, poly_featurizer, grid_step=0.01):
    x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, grid_step), np.arange(y_min, y_max, grid_step)
    )

    # The decision boundary is where the predicted probability is 0.5.
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.decision_function(poly_featurizer.transform(grid))
    plt.contour(xx, yy, Z.reshape(xx.shape), levels=[0], colors="black")
```

For two variables $x_1$ and $x_2$, the polynomial features of degree **exactly** $d\ge 1$ are:

$$\large \{x_1^d, x_1^{d-1}x_2, \ldots, x_2^d\} = \{x_1^i x_2^j : i+j=d,\ i,j \in \mathbb{Z}_{\ge 0}\}.$$

For example, the features of degree **up to** $d=3$, including the constant, are:

$$\large 1, x_1, x_2,  x_1^2, x_1x_2, x_2^2, x_1^3, x_1^2x_2, x_1x_2^2, x_2^3$$

Pascal's triangle gives the counts for $d=4,5,\ldots$. With two variables, there are $d+1$ features of degree exactly $d$ and $\binom{d+2}{2}$ up to degree $d$, including the constant.
For $p$ variables, the latter count is $\binom{p+d}{d}$. This can be costly: for 100 variables and $d=10$, we get more than 46 trillion features, usually far more than we need.


We will use `sklearn`'s implementation of logistic regression. We expand $X$ up to degree 7, omitting the constant since the classifier fits its own intercept. This leaves $\binom{9}{2}-1=35$ features.


```{code-cell} ipython3
poly = PolynomialFeatures(degree=7, include_bias=False)
X_poly = poly.fit_transform(X)
```


```{code-cell} ipython3
X_poly.shape
```

Let's train logistic regression with $C = 10^{-2}$. We use $C$ for the inverse regularization strength; in scikit-learn 1.10, we pass `alpha=1 / C`. We use the `newton-cholesky` solver with a tight tolerance so that even the weakly regularized models converge reliably on this small dataset.


```{code-cell} ipython3
C = 1e-2
logit = LogisticRegression(alpha=1 / C, solver="newton-cholesky", tol=1e-9)
logit.fit(X_poly, y)

plot_boundary(logit, X, poly, grid_step=0.01)

plt.scatter(X[y == 1, 0], X[y == 1, 1], c="blue", label="Released")
plt.scatter(X[y == 0, 0], X[y == 0, 1], c="orange", label="Faulty")
plt.xlabel("Test 1")
plt.ylabel("Test 2")
plt.title(f"2 tests of microchips. Logit with C={C:g}")
plt.legend()

print("Accuracy on training set:", round(logit.score(X_poly, y), 3))
```

We could now try increasing $C$ to 1. In doing this, we weaken regularization, and the solution can now have greater values (in absolute value) of model weights than previously. Now the accuracy of the classifier on the training set improves to 0.831.


```{code-cell} ipython3
C = 1
logit = LogisticRegression(alpha=1 / C, solver="newton-cholesky", tol=1e-9)
logit.fit(X_poly, y)

plot_boundary(logit, X, poly, grid_step=0.005)

plt.scatter(X[y == 1, 0], X[y == 1, 1], c="blue", label="Released")
plt.scatter(X[y == 0, 0], X[y == 0, 1], c="orange", label="Faulty")
plt.xlabel("Test 1")
plt.ylabel("Test 2")
plt.title(f"2 tests of microchips. Logit with C={C:g}")
plt.legend()

print("Accuracy on training set:", round(logit.score(X_poly, y), 3))
```

Then, why don't we increase $C$ even more, up to 10,000? The more intricate boundary suggests overfitting. Training accuracy rises to 0.873, only five more correct predictions than with the smoother boundary at $C=1$. Our second model might work better on new data, but we need validation to check.


```{code-cell} ipython3
C = 1e4
logit = LogisticRegression(alpha=1 / C, solver="newton-cholesky", tol=1e-9)
logit.fit(X_poly, y)

plot_boundary(logit, X, poly, grid_step=0.005)

plt.scatter(X[y == 1, 0], X[y == 1, 1], c="blue", label="Released")
plt.scatter(X[y == 0, 0], X[y == 0, 1], c="orange", label="Faulty")
plt.xlabel("Test 1")
plt.ylabel("Test 2")
plt.title(f"2 tests of microchips. Logit with C={C:g}")
plt.legend()

print("Accuracy on training set:", round(logit.score(X_poly, y), 3))
```

To discuss the results, let's write the objective minimized by logistic regression with $L_2$ regularization:

$$\large J(w,b) = \mathcal{L}(w,b) + \frac{1}{2C}\lVert w\rVert_2^2,$$

where

- $\mathcal{L}$ is the logistic loss summed over the training set;
- $w$ contains the polynomial feature weights, and the intercept $b$ is not penalized;
- $C>0$ is the inverse regularization strength ($\alpha=1/C$).

**What have we learned so far?**
- The larger the parameter $C$, the weaker the penalty and the more complex the decision boundary can become.
- If regularization is too strong, i.e. $C$ is too small, the $L_2$ penalty shrinks the weights toward zero without generally setting them exactly to zero. The model may accept a relatively large loss $\mathcal{L}$ to keep the weights small and underfit, as in our first case.
- On the contrary, if regularization is too weak, i.e. $C$ is too large, a vector $w$ with high absolute value components can become the solution to the optimization problem. In this case, $\mathcal{L}$ has a greater contribution to the optimized functional $J$. Loosely speaking, the model is too "afraid" to be mistaken on the objects from the training set and may therefore overfit, as the third example suggests.
- Logistic regression will not "understand" (or "learn") what value of $C$ to choose as it does with the weights $w$. That is to say, it can not be determined by solving the optimization problem in logistic regression. We have seen a similar situation before -- a decision tree can not "learn" what depth limit to choose during the training process. Therefore, $C$ is a model hyperparameter that is tuned on cross-validation; so is `max_depth` in a tree.

**Regularization parameter tuning**

Using this example, let's identify the value of $C$ with the highest mean validation accuracy on our grid. `LogisticRegressionCV` evaluates each candidate by cross-validation and refits the selected model on all the data. This class is designed specifically for logistic regression (effective algorithms with well-known search parameters). For an arbitrary model, use `GridSearchCV`, `RandomizedSearchCV`, or special algorithms for hyperparameter optimization such as the one implemented in `hyperopt`.


```{code-cell} ipython3
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)

c_values = np.logspace(-2, 3, 500)

logit_searcher = LogisticRegressionCV(
    alphas=1 / c_values, cv=skf, scoring="accuracy", solver="newton-cholesky", tol=1e-9
)
logit_searcher.fit(X_poly, y);
```


```{code-cell} ipython3
best_c = 1 / logit_searcher.alpha_
# scores_ has axes (fold, l1_ratio, alpha); we use only L2 (l1_ratio=0).
mean_scores = logit_searcher.scores_[:, 0, :].mean(axis=0)
print("Selected C:", best_c)
print("Mean CV accuracy:", mean_scores.max())
```

Let's plot the mean accuracy on the five validation folds against $C$. A logarithmic scale lets us see the entire grid.


```{code-cell} ipython3
plt.semilogx(c_values, mean_scores)
plt.xlabel("C")
plt.ylabel("Mean CV accuracy");
```

Finally, let's zoom in on the best values of $C$. Three neighboring grid points tie for the highest mean accuracy. The search selects the first of them, $C\approx 150.78$.


```{code-cell} ipython3
near_best = (0.75 * best_c <= c_values) & (c_values <= 1.25 * best_c)
plt.plot(c_values[near_best], mean_scores[near_best], marker=".")
plt.xlabel("C")
plt.ylabel("Mean CV accuracy");
```

These are called validation curves. Here we plotted the cross-validation scores ourselves. In [Part 5](topic04_part5), we'll use scikit-learn's `validation_curve` to compute training and validation scores together.

### Useful resources
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-4-linear-classification-and-regression-44a41b9b5220) based on this notebook
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/323890/) on Habrahabr with ~ the same material. And a [lecture](https://www.youtube.com/watch?v=oTXGQ-_oqvI) on YouTube
- A nice and concise overview of linear models is given in the book [“Deep Learning”](https://www.deeplearningbook.org/) (I. Goodfellow, Y. Bengio, and A. Courville).
- Linear models are covered practically in every ML book. We recommend “Pattern Recognition and Machine Learning” (C. Bishop) and “Machine Learning: A Probabilistic Perspective” (K. Murphy).
- If you prefer a thorough overview of linear models from a statistician’s viewpoint, then look at “The elements of statistical learning” (T. Hastie, R. Tibshirani, and J. Friedman).
- The book “Machine Learning in Action” (P. Harrington) will walk you through implementations of classic ML algorithms in pure Python.
- [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) library. These guys work hard on writing really clear documentation.
- Scipy 2017 [scikit-learn tutorial](https://github.com/amueller/scipy-2017-sklearn) by Alex Gramfort and Andreas Mueller.
- One more [ML course](https://github.com/diefimov/MTH594_MachineLearning) with very good materials.
- [Implementations](https://github.com/rushter/MLAlgorithms) of many ML algorithms. Search for linear regression and logistic regression.
