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

(topic04_part5)=


# Topic 4. Linear Classification and Regression
## Part 5. Validation and Learning Curves

```{figure} /_static/img/ods_stickers.jpg
```

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Nerses Bagiyan](https://www.linkedin.com/in/nersesbagiyan/), [Yulia Klimushina](https://www.linkedin.com/in/yuliya-klimushina-7168a9139), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


## Article outline

```{contents}
```


```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt


from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
```

Now that we have an idea of model validation, cross-validation, and regularization, let's consider the bigger question:

**What to do if the quality of the model is dissatisfying?**

- Should we make the model more complicated or more simple?
- Should we add more features?
- Do we simply need more data for training?

The answers to these questions are not obvious. In particular, sometimes a more complex model can lead to a deterioration in performance. Other times, adding new observations will not bring noticeable changes. In fact, the ability to make the right decision and choose the right method to improve the model distinguishes a good professional from a bad one.

We will work with our data on customer churn of a telecom operator.


```{code-cell} ipython3
# Use the repository copy when running from the topic directory.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "telecom_churn.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
data = pd.read_csv(DATA_PATH + "telecom_churn.csv").drop("State", axis=1)
data["International plan"] = data["International plan"].map({"Yes": 1, "No": 0})
data["Voice mail plan"] = data["Voice mail plan"].map({"Yes": 1, "No": 0})

y = data["Churn"].astype("int").values
X = data.drop("Churn", axis=1).values
```

**We will train a linear SVM on degree-2 polynomial features using stochastic gradient descent (SGD). Later in the course, we will have a separate article on this topic.**


```{code-cell} ipython3
alphas = np.logspace(-4, 0, 20)
sgd_model = SGDClassifier(loss="hinge", random_state=17)
svm_pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2)),
        ("sgd_model", sgd_model),
    ]
)
val_train, val_test = validation_curve(
    estimator=svm_pipe,
    X=X,
    y=y,
    param_name="sgd_model__alpha",
    param_range=alphas,
    cv=5,
    scoring="roc_auc",
)
```

**As a first step, we will construct validation curves showing how ROC AUC on the training and validation sets varies with the regularization parameter $\alpha$.** The lines show the means over five folds, and the shaded bands extend one standard deviation above and below each mean.


```{code-cell} ipython3
def plot_with_err(x, data, **kwargs):
    mu, std = data.mean(1), data.std(1)
    lines = plt.plot(x, mu, "-", **kwargs)
    plt.fill_between(
        x,
        mu - std,
        mu + std,
        edgecolor="none",
        facecolor=lines[0].get_color(),
        alpha=0.2,
    )


plt.figure()
plot_with_err(alphas, val_train, label="training scores")
plot_with_err(alphas, val_test, label="validation scores")
plt.xscale("log")
plt.xlabel(r"$\alpha$")
plt.ylabel("ROC AUC")
plt.legend()
plt.grid(True);
```

Mean validation ROC AUC peaks at about 0.890 near $\alpha = 0.013$. Moving to the right increases regularization without changing the number of features.

- For overly simple models, training and validation scores tend to be close and low, suggesting **underfitting**. Here both scores fall somewhat as regularization gets stronger beyond the peak.

- For overly complex models, training scores can be much higher than validation scores. This gap can indicate **overfitting**: with too many parameters or too little regularization, the model may fit noise. Here the gap widens at small $\alpha$, but training AUC also drops. With the default SGD learning rate schedule, $\alpha$ affects the step size as well as regularization.

### How much data is needed?

More training data can help, but not always. How can we tell whether new data will help in a given situation? For example, is it worth paying annotators $N$ dollars to double the dataset?

Since the new data can be unavailable, it is reasonable to vary the size of the training set and see how the quality of the solution depends on the amount of training data. This is how we get **learning curves**.

The idea is simple: we plot the training and validation scores as a function of the number of examples used in training. We fix the hyperparameters and refit the model at each size. Unlike the validation curve above, these learning curves use exactly five passes over each training subset (`max_iter=5, tol=None`), so the optimizer may not have converged.


```{code-cell} ipython3
def plot_learning_curve(degree=2, alpha=0.01):
    train_sizes = np.linspace(0.05, 1, 20)
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=degree)),
            (
                "sgd_model",
                SGDClassifier(random_state=17, alpha=alpha, max_iter=5, tol=None),
            ),
        ]
    )
    N_train, val_train, val_test = learning_curve(
        svm_pipe, X, y, train_sizes=train_sizes, cv=5, scoring="roc_auc"
    )
    plt.figure()
    plot_with_err(N_train, val_train, label="training scores")
    plot_with_err(N_train, val_test, label="validation scores")
    plt.xlabel("Training Set Size")
    plt.ylabel("ROC AUC")
    plt.legend()
    plt.grid(True)
```

Let's see what we get for the same linear model on degree-2 features. We will set the regularization coefficient to be quite large.


```{code-cell} ipython3
plot_learning_curve(degree=2, alpha=10)
```

With just 133 training examples, the gap between training and validation ROC AUC is large (0.885 vs. 0.604), suggesting overfitting. With 2,666 examples, the scores are much closer (0.714 vs. 0.693). Both are relatively low, suggesting underfitting.

The curves fluctuate, so we can't conclude that more data won't help. But if both curves level off at low scores, it may be better to reduce regularization first.

This case is particularly interesting for business. Even if we increase the size of the dataset by 10x, the additional data may not help without a change in model complexity. Therefore the strategy of "set once, then use 10 times" might not work.

What happens if we reduce the regularization coefficient to 0.05?

```{code-cell} ipython3
plot_learning_curve(degree=2, alpha=0.05)
```

The gap narrows as validation ROC AUC rises from about 0.715 to 0.881. The curve flattens toward the right, so further gains from more data may be small.

Now, what if we reduce regularization even further by setting $\alpha = 10^{-4}$?

```{code-cell} ipython3
plot_learning_curve(degree=2, alpha=1e-4)
```

As the training set grows, training ROC AUC generally falls while validation ROC AUC rises. At 2,666 examples, both scores are lower than for $\alpha = 0.05$ (0.871 vs. 0.904 for training and 0.829 vs. 0.881 for validation). The wider gap suggests more overfitting, but five passes may also be too few for SGD.

Constructing these curves can help understand which way to go and how to properly adjust the complexity of the model for new data.

**Conclusions on the learning and validation curves:**

The conclusions below use error, where lower is better. For ROC AUC, as in our plots, higher is better.

- Training error alone does not tell us how well the model generalizes
- Cross-validation error estimates how well the model generalizes to new data from the same distribution
- A **validation curve** shows training and validation results as we vary a hyperparameter, often one that controls model complexity:
    + if the two curves are close to each other and both errors are large, it is a sign of *underfitting*
    + if training error is much lower than validation error, it is a sign of *overfitting*
- A **learning curve** shows training and validation results as we vary the number of training observations:
    + if both errors level off close together at a high value, increasing model complexity may help more than adding data
    + if validation error is still falling and remains above training error, adding new data may improve the result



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
