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

(assignment04_solution)=

# Assignment #4 (demo). Exploring OLS, Lasso and Random Forest in a regression task. Solution

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

Author: [Yury Kashnitsky](https://www.linkedin.com/in/kashnitskiy/). All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a6-demo-linear-models-and-rf-for-regression) + [solution](https://www.kaggle.com/code/kashnitsky/a6-demo-regression-solution).**


```{figure} /_static/img/wine_quality.jpg
:width: 444px
:alt: Wine quality
```

**Compare your results with the solution and submit your answers in [this](https://docs.google.com/forms/d/1aHyK58W6oQmNaqEfvpLTpo6Cb0-ntnvJ18rZcvclkvw/viewform) web form.**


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
y = data["quality"]
X = data.drop("quality", axis=1)

X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.3, random_state=17
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_holdout_scaled = scaler.transform(X_holdout)
```

There are 3,428 training rows and 1,470 holdout rows, with no missing values.

## Linear regression

**Train a linear regression model (Ordinary Least Squares) on the scaled features.**


```{code-cell} ipython3
linreg = LinearRegression()
linreg.fit(X_train_scaled, y_train);
```

**Question 1:** What are the mean squared errors of the model predictions on the training and holdout sets?


```{code-cell} ipython3
print(
    "Mean squared error (train): %.3f"
    % mean_squared_error(y_train, linreg.predict(X_train_scaled))
)
print(
    "Mean squared error (holdout): %.3f"
    % mean_squared_error(y_holdout, linreg.predict(X_holdout_scaled))
)
```

**Sort features by the absolute values of their coefficients. For standardized features, each coefficient gives the change in predicted wine quality for a one-standard-deviation increase in that feature, holding the others fixed. It's handy to use `pandas.DataFrame` here.**

**Question 2:** Which feature has the largest absolute coefficient in this linear regression model?


```{code-cell} ipython3
linreg_coef = pd.DataFrame(
    {"coef": linreg.coef_, "coef_abs": np.abs(linreg.coef_)},
    index=data.columns.drop("quality"),
)
linreg_coef.sort_values(by="coef_abs", ascending=False)
```

**Density** has the largest absolute coefficient (signed value: −0.666). This describes the fitted model, not a causal effect.

## Lasso regression

**Train a LASSO model with $\alpha = 0.01$ on the scaled data. Again, set `random_state=17`.**

LASSO adds an $L_1$ penalty to half the mean squared error. With $n$ training examples, intercept $b$ and slope vector $w$, the objective is

$$\frac{1}{2n}\sum_{i=1}^n (y_i-b-x_i^\top w)^2+\alpha\sum_j |w_j|.$$

LASSO can shrink some coefficients exactly to zero, whereas ridge regression typically shrinks them toward zero without eliminating them.


```{code-cell} ipython3
lasso1 = Lasso(alpha=0.01, random_state=17)
lasso1.fit(X_train_scaled, y_train)
```

**Which features have zero coefficients in this LASSO model?**


```{code-cell} ipython3
lasso1_coef = pd.DataFrame(
    {"coef": lasso1.coef_, "coef_abs": np.abs(lasso1.coef_)},
    index=data.columns.drop("quality"),
)
lasso1_coef.sort_values(by="coef_abs", ascending=False)
```

At $\alpha = 0.01$, three coefficients are zero: `fixed acidity`, `citric acid` and `total sulfur dioxide`.

**Train `LassoCV` with `random_state=17` on the scaled training set. Which $\alpha$ gives the lowest mean MSE in five-fold cross-validation?**

```{code-cell} ipython3
alphas = np.logspace(-6, 2, 200)
lasso_cv = LassoCV(random_state=17, cv=5, alphas=alphas)
lasso_cv.fit(X_train_scaled, y_train)
lasso_cv.alpha_
```

The holdout is untouched, but `LassoCV` sees data scaled **before** its internal folds are created. Each validation fold therefore contributes to the scaling statistics. Check the choice of $\alpha$ using `GridSearchCV` with a pipeline that fits `StandardScaler` and `Lasso` inside each fold. Use the same 200 values, five folds and `scoring="neg_mean_squared_error"`. Use this pipeline's refitted model for the next two questions.

```{code-cell} ipython3
lasso_pipeline = Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(random_state=17))])
lasso_search = GridSearchCV(
    lasso_pipeline, {"lasso__alpha": alphas}, cv=5, scoring="neg_mean_squared_error"
)
lasso_search.fit(X_train, y_train)
tuned_lasso = lasso_search.best_estimator_.named_steps["lasso"]
tuned_lasso.alpha
```

Both approaches select the same penalty here. That need not happen on other datasets.

**Question 3:** Which feature has a zero coefficient in the tuned LASSO model?


```{code-cell} ipython3
lasso_cv_coef = pd.DataFrame(
    {"coef": tuned_lasso.coef_, "coef_abs": np.abs(tuned_lasso.coef_)},
    index=data.columns.drop("quality"),
)
lasso_cv_coef.sort_values(by="coef_abs", ascending=False)
```

At the selected $\alpha \approx 0.00028331$, only **citric acid** has a zero coefficient.

**Question 4:** What are the mean squared errors of the tuned LASSO predictions on the training and holdout sets?


```{code-cell} ipython3
print(
    "Mean squared error (train): %.3f"
    % mean_squared_error(y_train, lasso_search.predict(X_train))
)
print(
    "Mean squared error (holdout): %.3f"
    % mean_squared_error(y_holdout, lasso_search.predict(X_holdout))
)
```

## Random Forest

**Train a Random Forest with default parameters except for `random_state=17`.** Trees don't require scaling, but to keep the same preprocessing, use a `Pipeline` with `StandardScaler` and the forest (step name `rf`). Pass it unscaled inputs so scaling stays local to each fold.


```{code-cell} ipython3
forest = RandomForestRegressor(random_state=17)
forest_pipeline = Pipeline([("scaler", StandardScaler()), ("rf", forest)])
forest_pipeline.fit(X_train, y_train);
```

**Question 5:** What are the RF model's training, mean cross-validation and holdout MSEs? Use `cross_val_score` with `scoring='neg_mean_squared_error'` and other arguments left at their defaults. Negate the mean score to get MSE.


```{code-cell} ipython3
print(
    "Mean squared error (train): %.3f"
    % mean_squared_error(y_train, forest_pipeline.predict(X_train))
)
print(
    "Mean squared error (cv): %.3f"
    % -cross_val_score(
        forest_pipeline, X_train, y_train, scoring="neg_mean_squared_error"
    ).mean()
)
print(
    "Mean squared error (holdout): %.3f"
    % mean_squared_error(y_holdout, forest_pipeline.predict(X_holdout))
)
```

**Tune `max_features` and `max_depth` with `GridSearchCV` using 5 folds and `scoring='neg_mean_squared_error'`. Again check mean cross-validation MSE and holdout MSE.**


```{code-cell} ipython3
forest_params = {
    "rf__max_depth": list(range(10, 25)),
    "rf__max_features": list(range(6, 12)),
}

# Parallelize the trees, not the grid search as well.
forest_pipeline.set_params(rf__n_jobs=-1)
locally_best_forest = GridSearchCV(
    forest_pipeline,
    forest_params,
    scoring="neg_mean_squared_error",
    cv=5,
    verbose=True,
)
locally_best_forest.fit(X_train, y_train);
```


```{code-cell} ipython3
locally_best_forest.best_params_, locally_best_forest.best_score_
```

**Question 6:** What are the tuned RF model's mean cross-validation and holdout MSEs? Use `cross_val_score` as in Question 5 on the best estimator, or equivalently negate `best_score_` for the same folds.


```{code-cell} ipython3
print(
    "Mean squared error (cv): %.3f"
    % -locally_best_forest.best_score_
)
print(
    "Mean squared error (holdout): %.3f"
    % mean_squared_error(y_holdout, locally_best_forest.predict(X_holdout))
)
```

The best settings are `max_depth=21` and `max_features=6`. The CV error may be optimistic because the same folds were used to select these settings.

**Output the tuned RF's impurity-based feature importances. Again, it's nice to present them as a DataFrame.**

**Question 7:** What is the most important feature, according to the tuned Random Forest model?


```{code-cell} ipython3
rf_importance = pd.DataFrame(
    locally_best_forest.best_estimator_.named_steps["rf"].feature_importances_,
    columns=["importance"],
    index=X.columns,
)
rf_importance.sort_values(by="importance", ascending=False)
```

**Alcohol** ranks first, with an impurity-based importance of about 0.206.

**Make conclusions about the performance of the 3 explored models in this particular prediction task.**

The tuned Random Forest has the lowest holdout MSE (0.366, versus 0.584 for OLS and 0.583 for tuned LASSO). It may capture nonlinear relationships or interactions that the linear models miss. However, 385 of the 1,470 holdout rows exactly match training rows, so these errors may be optimistic for new wines.

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 4
:class: tip

Cracked the wine regression demo? Work with sparse data, engineer features, set up proper validation, and **beat baselines in the "Alice" Kaggle competition** (intruder detection via web sessions) in [Bonus Assignment 4](bonus04) (full assignment + reference solution included in the Bonus Assignments pack).
```
