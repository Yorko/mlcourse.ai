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

(assignment04)=

# Assignment #4 (demo). Exploring OLS, Lasso and Random Forest in a regression task

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

Author: [Yury Kashnitsky](https://www.linkedin.com/in/kashnitskiy/). All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a6-demo-linear-models-and-rf-for-regression) + [solution](https://www.kaggle.com/code/kashnitsky/a6-demo-regression-solution).**

```{figure} /_static/img/wine_quality.jpg
:width: 444px
:alt: Wine quality
```

**Fill in the missing code and choose answers in [this](https://docs.google.com/forms/d/1aHyK58W6oQmNaqEfvpLTpo6Cb0-ntnvJ18rZcvclkvw/viewform) web form.**


This page is read-only. To complete the exercises, open an editable copy in Jupyter.

```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
```

**We are working with the white wines from the [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).** There is no need to download the file manually.


```{code-cell} ipython3
# Use the repository copy when running from the topic directory.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "winequality-white.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
data = pd.read_csv(DATA_PATH + "winequality-white.csv", sep=";")
```


```{code-cell} ipython3
data.head()
```


```{code-cell} ipython3
data.info()
```

**Separate the target (`quality`), split the data 70:30 (30% holdout, `random_state=17`), and fit `StandardScaler` on the training set only. Use it to transform both sets. For cross-validation, fit a fresh scaler within each training fold.**


```{code-cell} ipython3
# Your code here
# y = None

# X_train, X_holdout, y_train, y_holdout = train_test_split
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform
# X_holdout_scaled = scaler.transform
```

## Linear regression

**Train a linear regression model (Ordinary Least Squares) on the scaled features.**


```{code-cell} ipython3
# Your code here
# linreg =
# linreg.fit
```

**Question 1:** What are the mean squared errors of the model predictions on the training and holdout sets?


```{code-cell} ipython3
# Your code here
# print("Mean squared error (train): %.3f"
# print("Mean squared error (holdout): %.3f" %
```

**Sort features by the absolute values of their coefficients. For standardized features, each coefficient gives the change in predicted wine quality for a one-standard-deviation increase in that feature, holding the others fixed. It's handy to use `pandas.DataFrame` here.**

**Question 2:** Which feature has the largest absolute coefficient in this linear regression model?


```{code-cell} ipython3
# Your code here
# linreg_coef = pd.DataFrame
# linreg_coef.sort_values
```

## Lasso regression

**Train a LASSO model with $\alpha = 0.01$ on the scaled data. Again, set `random_state=17`.**

LASSO adds an $L_1$ penalty to half the mean squared error. With $n$ training examples, intercept $b$ and slope vector $w$, the objective is

$$\frac{1}{2n}\sum_{i=1}^n (y_i-b-x_i^\top w)^2+\alpha\sum_j |w_j|.$$

LASSO can shrink some coefficients exactly to zero, whereas ridge regression typically shrinks them toward zero without eliminating them.


```{code-cell} ipython3
# Your code here
# lasso1 = Lasso
# lasso1.fit
```

**Which features have zero coefficients in this LASSO model?**


```{code-cell} ipython3
# Your code here
# lasso1_coef = pd.DataFrame
# lasso1_coef.sort_values
```

**Train `LassoCV` with `random_state=17` on the scaled training set. Which $\alpha$ gives the lowest mean MSE in five-fold cross-validation?**

```{code-cell} ipython3
# Your code here
# alphas = np.logspace(-6, 2, 200)
# lasso_cv = LassoCV(...)
# lasso_cv.fit(...)
# lasso_cv.alpha_
```

The holdout is untouched, but `LassoCV` sees data scaled **before** its internal folds are created. Each validation fold therefore contributes to the scaling statistics. Check the choice of $\alpha$ using `GridSearchCV` with a pipeline that fits `StandardScaler` and `Lasso` inside each fold. Use the same 200 values, five folds and `scoring="neg_mean_squared_error"`. Use this pipeline's refitted model for the next two questions.

```{code-cell} ipython3
# Your code here
# lasso_pipeline = Pipeline([("scaler", ...), ("lasso", ...)])
# lasso_search = GridSearchCV(...)
# lasso_search.fit(X_train, y_train)
# tuned_lasso = lasso_search.best_estimator_.named_steps["lasso"]
# tuned_lasso.alpha
```

**Question 3:** Which feature has a zero coefficient in the tuned LASSO model?


```{code-cell} ipython3
# Your code here
# lasso_cv_coef = pd.DataFrame
# lasso_cv_coef.sort_values
```

**Question 4:** What are the mean squared errors of the tuned LASSO predictions on the training and holdout sets?


```{code-cell} ipython3
# Your code here
# print("Mean squared error (train): %.3f"
# print("Mean squared error (holdout): %.3f" %
```

## Random Forest

**Train a Random Forest with default parameters except for `random_state=17`.** Trees don't require scaling, but to keep the same preprocessing, use a `Pipeline` with `StandardScaler` and the forest (step name `rf`). Pass it unscaled inputs so scaling stays local to each fold.


```{code-cell} ipython3
# Your code here
# forest = RandomForestRegressor
# forest_pipeline = Pipeline
# forest_pipeline.fit
```

**Question 5:** What are the RF model's training, mean cross-validation and holdout MSEs? Use `cross_val_score` with `scoring='neg_mean_squared_error'` and other arguments left at their defaults. Negate the mean score to get MSE.


```{code-cell} ipython3
# Your code here
# print("Mean squared error (train): %.3f" %
# print("Mean squared error (cv): %.3f" %
# print("Mean squared error (holdout): %.3f" %
```

**Tune `max_features` and `max_depth` with `GridSearchCV` using 5 folds and `scoring='neg_mean_squared_error'`. Again check mean cross-validation MSE and holdout MSE.**


```{code-cell} ipython3
# Your code here
# forest_params = {'rf__max_depth': list(range(10, 25)),
#                  'rf__max_features': list(range(6, 12))}

# locally_best_forest = GridSearchCV
# locally_best_forest.fit
```


```{code-cell} ipython3
# locally_best_forest.best_params_, locally_best_forest.best_score_
```

**Question 6:** What are the tuned RF model's mean cross-validation and holdout MSEs? Use `cross_val_score` as in Question 5 on the best estimator, or equivalently negate `best_score_` for the same folds.


```{code-cell} ipython3
# Your code here
# print("Mean squared error (cv): %.3f" %
# print("Mean squared error (holdout): %.3f" %
```

**Output the tuned RF's impurity-based feature importances. Again, it's nice to present them as a DataFrame.**

**Question 7:** What is the most important feature, according to the tuned Random Forest model?


```{code-cell} ipython3
# Your code here
# rf_importance = pd.DataFrame  
# rf_importance.sort_values  
```

**Make conclusions about the performance of the 3 explored models in this particular prediction task.**
