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

(assignment10)=

# Assignment #10 (demo). Gradient boosting

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

Your task is to beat at least two benchmarks from the [Flight Delays competition on Kaggle](https://www.kaggle.com/c/flight-delays-spring-2018). We'll walk through a two-feature XGBoost baseline and describe how the author built the second benchmark. The rest is up to you. If submissions are closed, compare your models on the same validation split instead.

```{figure} /_static/img/xgboost_meme.jpg
:alt: XGBoost meme
:width: 444px
```

```{code-cell} ipython3
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
```

When running this notebook from its directory in the cloned repository, use the local data. Otherwise, load the files from GitHub.

```{code-cell} ipython3
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "flight_delays_train.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```

Load the labeled training set and the unlabeled test set.

```{code-cell} ipython3
train = pd.read_csv(DATA_PATH + "flight_delays_train.csv")
test = pd.read_csv(DATA_PATH + "flight_delays_test.csv")
```

Let's inspect the features available for each flight.

```{code-cell} ipython3
train.head()
```

The target, `dep_delayed_15min`, indicates whether a flight's departure was delayed by more than 15 minutes (`Y` for yes, `N` for no). The test set has the same features but no target column.

```{code-cell} ipython3
test.head()
```

For the baseline, take just the flight distance (`Distance`) and departure time (`DepTime`). Set aside 30% of the labeled data for validation. Keep the same split when comparing models.

```{code-cell} ipython3
X_train = train[["Distance", "DepTime"]].to_numpy()
y_train = train["dep_delayed_15min"].map({"Y": 1, "N": 0}).to_numpy()
X_test = test[["Distance", "DepTime"]].to_numpy()

X_train_part, X_valid, y_train_part, y_valid = train_test_split(
    X_train, y_train, test_size=0.3, random_state=17
)
```

Fit XGBoost on the remaining 70% and measure ROC AUC on the validation set. Use the probability of class 1, not a hard class prediction.

```{code-cell} ipython3
xgb_model = XGBClassifier(random_state=17)

xgb_model.fit(X_train_part, y_train_part)
xgb_valid_pred = xgb_model.predict_proba(X_valid)[:, 1]

roc_auc_score(y_valid, xgb_valid_pred)
```

The holdout ROC AUC is about **0.70**. The original two-feature submission scored **0.68202** on the Kaggle leaderboard. These scores come from different datasets, and XGBoost defaults can also change between versions.

Now refit on all labeled flights and write the test probabilities in the original row order.

```{code-cell} ipython3
xgb_model.fit(X_train, y_train)
xgb_test_pred = xgb_model.predict_proba(X_test)[:, 1]

pd.Series(xgb_test_pred, name="dep_delayed_15min").to_csv(
    "xgb_2feat.csv", index_label="id", header=True
)
```

The resulting `xgb_2feat.csv` contains one probability per test flight. To improve on this baseline, consider how the route, carrier, and date might affect the chance of a delay.

The author built the second benchmark as follows:

1. Keep `Distance` and `DepTime` unchanged. Combine `Origin` and `Dest` into a route feature called `Flight`.
2. One-hot encode `Month`, `DayofMonth`, `DayOfWeek`, `UniqueCarrier`, and `Flight`. The original approach used `LabelBinarizer` separately for each column. You can also use `OneHotEncoder(handle_unknown="ignore")` to handle unseen categories.
3. Train logistic regression and XGBoost. Use cross-validation to tune the tree complexity first, then fix the number of trees at 500 and tune the learning rate.
4. Obtain out-of-fold class-1 probabilities from each model with `cross_val_predict(..., method="predict_proba")[:, 1]`. Try several weights $w \in [0,1]$ and compare the ROC AUC of the blends $w p_{\mathrm{logit}} + (1-w) p_{\mathrm{xgb}}$.
5. Refit both models on all the training data and apply the chosen weight to their test probabilities.

If you are evaluating locally, do the tuning and blending on the training portion only, with preprocessing fitted inside each fold. Save the validation set for the final comparison.

You don't have to follow this recipe. For instance, you might add a couple of useful features and train a random forest with a thousand trees. Good luck!

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 10
:class: tip

Work through the math and **implement gradient boosting from scratch** with log loss, MSE, and RMSLE. Visualize the residuals at each iteration in [Bonus Assignment 10](bonus10) (full assignment and reference solution included in the Bonus Assignments pack).
```
