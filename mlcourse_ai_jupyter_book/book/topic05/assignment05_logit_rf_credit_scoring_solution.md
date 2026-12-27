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

(assignment05_solution)=

# Assignment #5 (demo). Logistic Regression and Random Forest in the credit scoring problem. Solution

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: Vitaly Radchenko. All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a5-demo-logit-and-rf-for-credit-scoring) + [solution](https://www.kaggle.com/code/kashnitsky/a5-demo-logit-and-rf-for-credit-scoring-sol).**

In this assignment, you will build models and answer questions using data on credit scoring.

Try the {ref}`assignment <assignment05>` before reading the solutions. Submit your answers in the [form](https://docs.google.com/forms/d/1gKt0DA4So8ohKAHZNCk58ezvg7K_tik26d9QND7WC6M/viewform).

Let's start with a warm-up exercise.

**Question 1.** Five jurors vote independently, each with a 70% probability of choosing the correct verdict. What is the probability that the majority reaches the correct verdict?

1. 70.00%
2. 83.20%
3. 83.69%
4. 87.50%

**Answer:** 3.

**Solution:**

The majority needs at least three correct votes. With independent votes, the number of correct decisions follows a binomial distribution with $N=5$ and $p=0.7$:

$$\mu = \sum_{i=3}^{5}\binom{5}{i}0.7^i(1-0.7)^{5-i} = 0.83692 \approx 83.69\%.$$

Great! Let's move on to machine learning.

## Credit scoring problem setup

### Problem

Predict whether a customer will become at least 90 days past due in the next two years. This is a binary classification problem, not a prediction of when the loan will be paid off.

### Data description

| Variable | Role | Description |
|:---------|:-----|:------------|
| `age` | Feature | Customer age in years |
| `DebtRatio` | Feature | Monthly debt payments, alimony and living expenses divided by monthly gross income |
| `NumberOfTime30-59DaysPastDueNotWorse` | Feature | Number of times 30–59 days past due in the previous two years |
| `NumberOfTimes90DaysLate` | Feature | Number of times at least 90 days past due |
| `NumberOfTime60-89DaysPastDueNotWorse` | Feature | Number of times 60–89 days past due in the previous two years |
| `MonthlyIncome` | Feature | Monthly income |
| `NumberOfDependents` | Feature | Number of dependents, excluding the customer |
| `SeriousDlqin2yrs` | Target | 1 for serious delinquency in the next two years, 0 otherwise |

Use scikit-learn 1.10 for the code below. Let's load the data and check the column types and missing values.

```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd

# Prefer the local copy when running from this directory in the course repository.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "credit_scoring_sample.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
data = pd.read_csv(DATA_PATH + "credit_scoring_sample.csv", sep=";")
data.head()
```

```{code-cell} ipython3
data.info()
```

Separate the features and target. Check the class balance before fitting a model.

```{code-cell} ipython3
X = data.drop(columns="SeriousDlqin2yrs")
y = data["SeriousDlqin2yrs"]
y.value_counts().sort_index().plot.bar(
    xlabel="Serious delinquency (0 = no, 1 = yes)", ylabel="Number of customers", rot=0
)
y.value_counts(normalize=True)
```

All three late-payment columns contain unusually large counts (96 and 98). We'll keep the supplied data unchanged for reproducibility; in real work, check the meaning of these values with the data provider. We'll impute missing feature values using medians learned **inside each training fold**, not on the full dataset before validation.

## Bootstrapping

**Question 2.** Estimate a 90% percentile bootstrap confidence interval for the mean age of customers with `SeriousDlqin2yrs == 1`. Follow the {ref}`bagging article <topic05_part1>`: set `np.random.seed(0)`, draw 1,000 samples of the same size with replacement using `np.random.randint`, and take the 5th and 95th percentiles of the sample means. Which interval do you get, in years?

1. 52.59 – 52.86
2. 45.71 – 46.13
3. 45.68 – 46.17
4. 52.56 – 52.88

**Answer:** 2.

**Solution:**

```{code-cell} ipython3
def get_bootstrap_samples(data, n_samples):
    """Generate samples using bootstrapping."""
    indices = np.random.randint(0, len(data), (n_samples, len(data)))
    samples = data[indices]
    return samples


def stat_intervals(stat, alpha):
    """Make an interval estimate."""
    boundaries = np.percentile(stat, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)])
    return boundaries


ages = X.loc[y == 1, "age"].to_numpy()
np.random.seed(0)
mean_ages = get_bootstrap_samples(ages, 1000).mean(axis=1)
print("90% interval:", stat_intervals(mean_ages, 0.1))
```

## Logistic regression

Use `class_weight="balanced"` to give more weight to the minority class. Putting the imputer and classifier in a pipeline ensures that cross-validation refits both steps for each training fold.

```{code-cell} ipython3
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def with_imputation(model):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


lr = with_imputation(
    LogisticRegression(
        solver="newton-cholesky", class_weight="balanced", max_iter=5000, random_state=5
    )
)
```

We'll use the traditional inverse regularization strength `C`: smaller values mean stronger regularization. In scikit-learn 1.10, `C` is deprecated in favor of `alpha = 1 / C`. The prefix `model__` selects a parameter of the pipeline's classifier. Leave the features in their original units for this search.

```{code-cell} ipython3
c_values = (0.0001, 0.001, 0.01, 0.1, 1, 10)
parameters = {"model__alpha": [1 / c for c in c_values]}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)
```

ROC AUC measures how well the model ranks positives above negatives, not how well its probabilities are calibrated. A random ranking has expected ROC AUC 0.5; a perfect one scores 1.

**Question 3.** Use `GridSearchCV` with `scoring="roc_auc"` and `cv=skf`. Which value of `C` gives the highest mean validation ROC AUC?

1. 0.0001
2. 0.001
3. 0.01
4. 0.1
5. 1
6. 10

**Answer:** 6.

**Solution:**

```{code-cell} ipython3
grid_search = GridSearchCV(lr, parameters, n_jobs=-1, scoring="roc_auc", cv=skf)
grid_search.fit(X, y)
best_alpha = grid_search.best_params_["model__alpha"]
print("Best C:", 1 / best_alpha)
pd.Series(grid_search.cv_results_["mean_test_score"], index=c_values, name="Mean ROC AUC")
```

The leading scores are very close. Winning this search does not mean the same setting will win on another sample.

**Question 4.** Call a model *stable* for this exercise if the standard deviation of its five validation ROC AUC scores is less than 0.005 (0.5 percentage points). Does the selected model meet this criterion? Save its mean ROC AUC for Question 8.

1. Yes
2. No

**Answer:** 1.

**Solution:**

```{code-cell} ipython3
logit_auc = grid_search.best_score_
print("Mean ROC AUC:", logit_auc)
print("Standard deviation:", grid_search.cv_results_["std_test_score"][grid_search.best_index_])
```

## Feature importance

**Question 5.** Refit logistic regression on all rows with the same `alpha` as in Question 3, but this time apply `StandardScaler` after median imputation. Which feature has the largest *absolute* coefficient?

1. age
2. NumberOfTime30-59DaysPastDueNotWorse
3. DebtRatio
4. NumberOfTimes90DaysLate
5. NumberOfTime60-89DaysPastDueNotWorse
6. MonthlyIncome
7. NumberOfDependents

**Answer:** 2.

**Solution:**

```{code-cell} ipython3
from sklearn.preprocessing import StandardScaler

scaled_lr = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(
        alpha=best_alpha, solver="newton-cholesky", class_weight="balanced",
        random_state=5, max_iter=5000,
    )),
])
scaled_lr.fit(X, y)
coefficients = pd.Series(scaled_lr.named_steps["model"].coef_[0], index=X.columns)
coefficients.sort_values(key=abs, ascending=False)
```

These coefficients measure changes in fitted log-odds per standard deviation, holding the other features fixed. Scaling changes the effect of regularization, so the selected `alpha` need not be optimal for this new fit.

**Question 6.** Apply the [softmax function](https://en.wikipedia.org/wiki/Softmax_function) to the seven *signed* coefficients from Question 5, excluding the intercept. What is the resulting value for `DebtRatio`, rounded to two decimal places?

1. 0.38
2. -0.02
3. 0.02
4. 0.24

**Answer:** 3.

**Solution:**

```{code-cell} ipython3
weights = np.exp(coefficients - coefficients.max())
print(weights["DebtRatio"] / weights.sum())
```

This is just a normalization exercise. The result is neither a class probability nor a measure of how much `DebtRatio` changes a customer's predicted risk.

**Question 7.** Return to the selected model from Question 3, refitted on all rows *without scaling*. Holding all other features fixed, by what factor do the predicted *odds* of serious delinquency change when age increases by 20 years? Round to two decimal places.

1. -0.01
2. 0.55
3. 8.32
4. 0.66

**Answer:** 2.

**Solution:**

```{code-cell} ipython3
unscaled_lr = grid_search.best_estimator_.named_steps["model"]
age_coef = pd.Series(unscaled_lr.coef_[0], index=X.columns)["age"]
np.exp(age_coef * 20)
```

A change of $\delta$ in a feature with coefficient $\beta$ adds $\beta\delta$ to the log-odds. The odds are therefore multiplied by $\exp(\beta\delta)$. Here they fall by about 45%. This is a model-based comparison, not a causal effect of aging or a 45-percentage-point drop in probability.

## Random Forest

Use 100 trees, balanced class weights, median imputation and the same folds as before.

```{code-cell} ipython3
from sklearn.ensemble import RandomForestClassifier

rf = with_imputation(
    RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
)
parameters = {
    "model__max_features": [1, 2, 4],
    "model__min_samples_leaf": [3, 5, 7, 9],
    "model__max_depth": [5, 10, 15],
}
```

**Question 8.** Use `GridSearchCV` with `scoring="roc_auc"` and `cv=skf`. How much higher is the best mean validation ROC AUC for the forest than for logistic regression in Question 3? Select the closest difference on the 0–1 scale.

1. 0.05
2. 0.04
3. 0.03
4. 0.02

**Answer:** 1.

**Solution:**

```{code-cell} ipython3
rf_grid_search = GridSearchCV(rf, parameters, n_jobs=-1, scoring="roc_auc", cv=skf)
rf_grid_search.fit(X, y)
print("Forest ROC AUC:", rf_grid_search.best_score_)
print("Improvement:", rf_grid_search.best_score_ - logit_auc)
```

**Question 9.** Which feature has the smallest impurity-based importance (`feature_importances_`) in the selected random forest?

1. age
2. NumberOfTime30-59DaysPastDueNotWorse
3. DebtRatio
4. NumberOfTimes90DaysLate
5. NumberOfTime60-89DaysPastDueNotWorse
6. MonthlyIncome
7. NumberOfDependents

**Answer:** 7.

**Solution:**

```{code-cell} ipython3
best_forest = rf_grid_search.best_estimator_.named_steps["model"]
pd.Series(best_forest.feature_importances_, index=X.columns).sort_values()
```

**Question 10.** Which advantage of logistic regression over a random forest does the odds-ratio calculation in Question 7 illustrate?

1. Shorter fitting time
2. Fewer hyperparameters to tune
3. Feature interpretability
4. A linear decision boundary

**Answer:** 3.

**Solution:**

The random forest ranks customers better on these validation folds, but logistic regression offers a direct interpretation of each coefficient in terms of odds, holding the other inputs fixed. The estimates from these searches are not independent test scores.

## Bagging

Use the same fold-local imputation as before. The parameter prefix `model__estimator__` addresses the base estimator inside the bagging classifier.

```{code-cell} ipython3
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import RandomizedSearchCV

parameters = {
    "model__max_features": [2, 3, 4],
    "model__max_samples": [0.5, 0.7, 0.9],
    "model__estimator__alpha": [10000, 1000, 100, 1, 0.1, 0.01],
}
```

**Question 11.** Fit a `BaggingClassifier` with 100 logistic regression estimators and `random_state=42`. Use `class_weight="balanced"`, `solver="newton-cholesky"` and `max_iter=5000` for each base estimator, without scaling. Try 20 of the 54 combinations using `RandomizedSearchCV` with `n_iter=20`, `scoring="roc_auc"`, `cv=skf` and `random_state=1`. What is the best mean validation ROC AUC as a percentage, rounded to two decimal places?

1. 80.59%
2. 80.12%
3. 79.62%
4. 76.50%

**Answer:** 1.

**Solution:**

The search fits 10,000 base models during cross-validation, plus the final refit. It is skipped during the book build; run the following cell locally to reproduce the result.

```{code-cell} ipython3
:tags: [skip-execution]

bg = with_imputation(
    BaggingClassifier(
        LogisticRegression(solver="newton-cholesky", class_weight="balanced", max_iter=5000),
        n_estimators=100,
        random_state=42,
    )
)
r_grid_search = RandomizedSearchCV(
    bg, parameters, n_jobs=-1, scoring="roc_auc", cv=skf, n_iter=20, random_state=1
)
r_grid_search.fit(X, y)
print(r_grid_search.best_score_, r_grid_search.best_params_)
```

The best mean ROC AUC is about 0.805857, or 80.59%. Each base learner uses two features and a bootstrap sample with 70% as many draws as there are training rows. The selected `alpha` is 0.01.

**Question 12.** Why might sampling different subsets of features and training examples improve the performance of the bagged logistic regressions?

1. Using as few features as possible is always best
2. Smaller samples always produce more accurate models
3. Less correlation between single models
4. Using more features always improves the ensemble

**Answer:** 3.

**Solution:**

Sampling different rows and features can make the models' errors less correlated, so averaging their predictions can reduce variance. Too little data or too few features can also weaken the individual models. The winning settings reflect a trade-off in this search, not a general rule.

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 5
:class: tip

Cracked the credit scoring demo? Compare Logistic Regression and Random Forest across credit scoring and high-dimensional movie review classification — and discover firsthand where Random Forest struggles — in [Bonus Assignment 5](bonus05) (full assignment + reference solution included in the Bonus Assignments pack).
```
