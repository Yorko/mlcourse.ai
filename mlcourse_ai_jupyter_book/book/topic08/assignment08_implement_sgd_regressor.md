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

(assignment08)=


# Assignment #8 (demo). Implementing an online regressor

```{figure} /_static/img/ods_stickers.jpg
:alt: Open Data Science community stickers
```

<p style="text-align: center;"><strong><a href="https://mlcourse.ai">mlcourse.ai</a> – Open Machine Learning Course</strong></p>

Author: [Yury Kashnitsky](https://yorko.github.io). Translated by [Sergey Oreshkov](https://www.linkedin.com/in/sergeoreshkov/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a8-demo-implementing-online-regressor) + [solution](https://www.kaggle.com/code/kashnitsky/a8-demo-implementing-online-regressor-solution).**

Here we'll implement a regressor trained with stochastic gradient descent (SGD). Fill in the missing code. If you do everything right, you'll pass a simple embedded test.

## Linear regression and stochastic gradient descent


```{code-cell} ipython3
import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

%config InlineBackend.figure_formats = set(['retina'])
```

Implement `SGDRegressor` according to the following specification:

- Inherit from `sklearn.base.BaseEstimator`.
- The constructor takes a learning rate `eta` ($10^{-3}$ by default) and a number of full passes over the training set, `n_epochs` (3 by default). Initialize two empty lists, `mse_` and `weights_`.
- `fit(X, y)` takes a two-dimensional NumPy array `X` and a one-dimensional target array `y`. Clear the history at the start of each fit, prepend a column of ones to `X` for the intercept and initialize the weight vector `w` to **zeros**.
- During each epoch, visit the rows in their given order. For each row $x_i$ (including the leading one), update **all** weights using the same residual: $w \leftarrow w + \eta (y_i - x_i^\top w)x_i$. See {ref}`the SGD derivation <stochastic-gradient-descent>`.
- After **each row update**, append a snapshot of the weights to `weights_` and the mean squared error (MSE) on the entire training set to `mse_`. Store the weights with the lowest training MSE in `w_` and return `self`.
- `predict(X)` prepends a column of ones to `X` and returns the vector of predictions using `w_`.

Recording the full training MSE after every update makes this exercise quadratic in the number of rows per epoch. For large datasets, monitor the loss less often or use a running estimate instead.


```{code-cell} ipython3
class SGDRegressor(BaseEstimator):
    # Your code here
    def __init__(self, eta=1e-3, n_epochs=3):
        pass

    def fit(self, X, y):
        pass

    def predict(self, X):
        pass
```

Let's predict height (in inches) from weight (in pounds).


```{code-cell} ipython3
# Prefer the local copy in a checkout of the course repository.
DATA_PATH = "../../../data/"
if not os.path.isfile(os.path.join(DATA_PATH, "weights_heights.csv")):
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
data_demo = pd.read_csv(DATA_PATH + "weights_heights.csv")
```


```{code-cell} ipython3
plt.scatter(data_demo["Weight"], data_demo["Height"])
plt.xlabel("Weight (lb)")
plt.ylabel("Height (inches)")
plt.grid();
```


```{code-cell} ipython3
X, y = data_demo["Weight"].values, data_demo["Height"].values
```

Reserve 30% of the data for validation. Fit the scaler on the training weights only, then use it to transform both sets.


```{code-cell} ipython3
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.3, random_state=17
)
```


```{code-cell} ipython3
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.reshape([-1, 1]))
X_valid_scaled = scaler.transform(X_valid.reshape([-1, 1]))
```

Fit `SGDRegressor` on `(X_train_scaled, y_train)` using the default hyperparameters.


```{code-cell} ipython3
# Your code here
```

Plot the training MSE against the number of SGD updates.


```{code-cell} ipython3
# Your code here
```

Report the minimum training MSE and its corresponding weight vector.


```{code-cell} ipython3
# Your code here
```

Plot the intercept $w_0$ and the slope $w_1$ over the course of training.


```{code-cell} ipython3
# Your code here
```

Predict heights for `X_valid_scaled` and compute the MSE against `y_valid`. Store it in `sgd_holdout_mse`.


```{code-cell} ipython3
sgd_holdout_mse = None  # Your code here
```

Fit `sklearn.linear_model.LinearRegression` on the same training data and store its validation MSE in `linreg_holdout_mse`.


```{code-cell} ipython3
linreg_holdout_mse = None  # Your code here
```


For this split and update schedule, the two validation MSEs should differ by less than $10^{-4}$ square inches. This is a check for this example, not a general guarantee about SGD.

```{code-cell} ipython3
if sgd_holdout_mse is None or linreg_holdout_mse is None:
    print("Complete both MSE calculations to run the check.")
elif abs(sgd_holdout_mse - linreg_holdout_mse) < 1e-4:
    print("Correct!")
else:
    print(f"Check your implementation: SGD MSE = {sgd_holdout_mse:.6f}, "
          f"linear regression MSE = {linreg_holdout_mse:.6f}.")
```
