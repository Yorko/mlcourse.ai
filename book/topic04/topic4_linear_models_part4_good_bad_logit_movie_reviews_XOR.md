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

(topic04_part4)=


# Topic 4. Linear Classification and Regression
## Part 4. When Logistic Regression Is Good and When It Is Not

```{figure} /_static/img/ods_stickers.jpg
```

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Nerses Bagiyan](https://www.linkedin.com/in/nersesbagiyan/), [Yulia Klimushina](https://www.linkedin.com/in/yuliya-klimushina-7168a9139), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


## Article outline

```{contents}
```

## 1. Analysis of IMDB movie reviews

Now for a little practice! We want to solve the problem of binary classification of IMDB movie reviews. We have a training set with marked reviews, 12500 reviews marked as good, another 12500 bad. Here, it's not easy to get started with machine learning right away because we don't have the matrix $X$; we need to prepare it. We will use a simple approach: the bag of words model. We learn a vocabulary from the training reviews. Each review is represented by a vector of word counts: a zero means the word is absent, and a positive value tells us how often it occurs. We could use binary presence indicators instead, but here we keep the counts. The idea is illustrated below:

```{figure} /_static/img/topic4_bag_of_words.svg
```

```{code-cell} ipython3
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
```

**To get started, we automatically download the dataset from [here](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz) and unarchive it along with the rest of the datasets in the data folder. The dataset is briefly described [here](https://ai.stanford.edu/~amaas/data/sentiment/). There are 12.5k good and 12.5k bad reviews in the test and training sets.**


```{code-cell} ipython3
import tarfile
from io import BytesIO

import requests

url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def load_imdb_dataset(extract_path, overwrite=False):
    if (
        os.path.isfile(os.path.join(extract_path, "aclImdb", "README"))
        and not overwrite
    ):
        print("IMDB dataset is already in place.")
        return

    print("Downloading the dataset from:  ", url)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with tarfile.open(mode="r:gz", fileobj=BytesIO(response.content)) as archive:
        archive.extractall(extract_path, filter="data")
```


```{code-cell} ipython3
# Reuse the Stanford dataset between runs. Change this directory if needed.
DATA_PATH = "../../_static/data/"

load_imdb_dataset(extract_path=DATA_PATH)
```


```{code-cell} ipython3
# change if you have it in alternative location
PATH_TO_IMDB = os.path.join(DATA_PATH, "aclImdb")

reviews_train = load_files(
    os.path.join(PATH_TO_IMDB, "train"), categories=["pos", "neg"]
)
text_train, y_train = reviews_train.data, reviews_train.target

reviews_test = load_files(os.path.join(PATH_TO_IMDB, "test"), categories=["pos", "neg"])
text_test, y_test = reviews_test.data, reviews_test.target
```


```{code-cell} ipython3
print("Number of documents in training data: %d" % len(text_train))
print(np.bincount(y_train))
print("Number of documents in test data: %d" % len(text_test))
print(np.bincount(y_test))
```

**Here are a few examples of the reviews.**


```{code-cell} ipython3
print(text_train[1])
```


```{code-cell} ipython3
y_train[1]  # bad review
```


```{code-cell} ipython3
text_train[2]
```


```{code-cell} ipython3
y_train[2]  # good review
```


```{code-cell} ipython3
# Optional: cache the train and test splits in the same data directory.
# import pickle
# with open(os.path.join(DATA_PATH, 'imdb_text_train.pkl'), 'wb') as f:
#     pickle.dump(text_train, f)
# with open(os.path.join(DATA_PATH, 'imdb_text_test.pkl'), 'wb') as f:
#     pickle.dump(text_test, f)
# with open(os.path.join(DATA_PATH, 'imdb_target_train.pkl'), 'wb') as f:
#     pickle.dump(y_train, f)
# with open(os.path.join(DATA_PATH, 'imdb_target_test.pkl'), 'wb') as f:
#     pickle.dump(y_test, f)
```

## 2. A Simple Word Count

**First, we will create a dictionary of all the words using CountVectorizer**


```{code-cell} ipython3
cv = CountVectorizer()
cv.fit(text_train)

len(cv.vocabulary_)
```

**If you look at the examples of "words" (let's call them tokens), you can see that we have omitted many of the important steps in text processing (automatic text processing can itself be a completely separate series of articles).**


```{code-cell} ipython3
print(cv.get_feature_names_out()[:50])
print(cv.get_feature_names_out()[50000:50050])
```

**Second, we encode each training review as a sparse row of word counts, with one column per token in the vocabulary.**


```{code-cell} ipython3
X_train = cv.transform(text_train)
X_train
```

**Let's see how our transformation worked**


```{code-cell} ipython3
print(text_train[19726])
```


```{code-cell} ipython3
X_train[19726:19727].nonzero()[1]
```


```{code-cell} ipython3
X_train[19726:19727].nonzero()
```

**Third, we will apply the same operations to the test set**


```{code-cell} ipython3
X_test = cv.transform(text_test)
```

**The next step is to train logistic regression.** With nearly 75,000 features, the optimizer may need more than 500 iterations to converge. We raise the iteration limit without relaxing the convergence tolerance.


```{code-cell} ipython3
%%time
logit = LogisticRegression(solver="lbfgs", random_state=7, max_iter=3000)
logit.fit(X_train, y_train)
```

**Let's look at accuracy on both the training and the test sets.**


```{code-cell} ipython3
round(logit.score(X_train, y_train), 3), round(logit.score(X_test, y_test), 3),
```

**Let's display the 25 most negative and 25 most positive coefficients.** Holding the other counts fixed, each additional occurrence of a word changes the log odds of a positive review by its coefficient.


```{code-cell} ipython3
def visualize_coefficients(classifier, feature_names, n_top_features=25):
    # get coefficients with large absolute values
    coef = classifier.coef_.ravel()
    positive_coefficients = np.argsort(coef)[-n_top_features:]
    negative_coefficients = np.argsort(coef)[:n_top_features]
    interesting_coefficients = np.hstack([negative_coefficients, positive_coefficients])
    # plot them
    plt.figure(figsize=(15, 5))
    colors = ["red" if c < 0 else "blue" for c in coef[interesting_coefficients]]
    plt.bar(np.arange(2 * n_top_features), coef[interesting_coefficients], color=colors)
    feature_names = np.array(feature_names)
    plt.xticks(
        np.arange(2 * n_top_features),
        feature_names[interesting_coefficients],
        rotation=60,
        ha="right",
    );
```


```{code-cell} ipython3
def plot_grid_scores(grid, param_name):
    plt.plot(
        grid.param_grid[param_name],
        grid.cv_results_["mean_train_score"],
        color="green",
        label="train",
    )
    plt.plot(
        grid.param_grid[param_name],
        grid.cv_results_["mean_test_score"],
        color="red",
        label="validation",
    )
    plt.legend();
```


```{code-cell} ipython3
visualize_coefficients(logit, cv.get_feature_names_out());
```

**Can we do better by tuning the regularization strength?** We'll use a pipeline so that each cross-validation fold fits `CountVectorizer` only on its training reviews. It then trains logistic regression on their counts and transforms the validation reviews with the same vocabulary. The test reviews never enter the search.


```{code-cell} ipython3
%%time
from sklearn.pipeline import make_pipeline

text_pipe_logit = make_pipeline(
    CountVectorizer(),
    LogisticRegression(solver="lbfgs", random_state=7, max_iter=3000),
)

text_pipe_logit.fit(text_train, y_train)
print(text_pipe_logit.score(text_test, y_test))
```


```{code-cell} ipython3
%%time
from sklearn.model_selection import GridSearchCV

# In scikit-learn 1.10+, alpha = 1 / C. Larger values mean stronger regularization.
param_grid_logit = {"logisticregression__alpha": np.logspace(0, 5, 6)}
grid_logit = GridSearchCV(
    text_pipe_logit, param_grid_logit, return_train_score=True, cv=3, n_jobs=-1
)

grid_logit.fit(text_train, y_train)
```

**Let's print the best regularization strength $\alpha$ and its mean cross-validation accuracy:**


```{code-cell} ipython3
grid_logit.best_params_, grid_logit.best_score_
```


```{code-cell} ipython3
plot_grid_scores(grid_logit, "logisticregression__alpha")
plt.xscale("log")
plt.xlabel("Regularization strength (alpha)");
```

For the held-out test set:


```{code-cell} ipython3
grid_logit.score(text_test, y_test)
```

**Now let's fit a random forest on the same word counts.** Here the tuned logistic regression achieves higher test accuracy than this untuned forest. We are comparing these particular fits, not claiming that one algorithm always wins.


```{code-cell} ipython3
from sklearn.ensemble import RandomForestClassifier
```


```{code-cell} ipython3
forest = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=17)
```


```{code-cell} ipython3
%%time
forest.fit(X_train, y_train)
```


```{code-cell} ipython3
round(forest.score(X_test, y_test), 3)
```

## 3. The XOR Problem
Let's now consider an example where linear models are worse.

Linear classification methods still define a very simple separating surface - a hyperplane. The most famous toy example of where classes cannot be divided by a hyperplane (or line) with no errors is "the XOR problem".

XOR is the "exclusive OR", a Boolean function with the following truth table:

```{figure} /_static/img/topic4_XOR_table.gif
```

In our two-dimensional example, the inputs to XOR are the tests $x_1>0$ and $x_2>0$. Each class occupies two diagonally opposite quadrants.


```{code-cell} ipython3
# creating dataset
rng = np.random.RandomState(0)
X = rng.randn(200, 2)
y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0)
```


```{code-cell} ipython3
plt.scatter(X[:, 0], X[:, 1], s=30, c=y, cmap=plt.cm.Paired);
```

Obviously, one cannot draw a single straight line to separate one class from another without errors. Therefore, logistic regression performs poorly with this task.


```{code-cell} ipython3
def plot_boundary(clf, X, y, plot_title):
    xx, yy = np.meshgrid(np.linspace(-3, 3, 50), np.linspace(-3, 3, 50))
    clf.fit(X, y)
    # The decision boundary is where the positive-class probability is 0.5.
    Z = clf.predict_proba(np.vstack((xx.ravel(), yy.ravel())).T)[:, 1]
    Z = Z.reshape(xx.shape)

    image = plt.imshow(
        Z,
        interpolation="nearest",
        extent=(xx.min(), xx.max(), yy.min(), yy.max()),
        aspect="auto",
        origin="lower",
        cmap=plt.cm.PuOr_r,
    )
    plt.contour(xx, yy, Z, levels=[0.5], linewidths=2)
    plt.scatter(X[:, 0], X[:, 1], s=30, c=y, cmap=plt.cm.Paired)
    plt.xticks(())
    plt.yticks(())
    plt.xlabel(r"$x_1$")
    plt.ylabel(r"$x_2$")
    plt.axis([-3, 3, -3, 3])
    plt.colorbar(image)
    plt.title(plot_title, fontsize=12)
    print(f"Training accuracy: {clf.score(X, y):.1%}")
```


```{code-cell} ipython3
plot_boundary(
    LogisticRegression(solver="lbfgs", max_iter=500), X, y, "Logistic Regression, XOR problem"
)
```

What if we give the model polynomial features up to degree two? For points off the axes, XOR is true exactly when $x_1x_2<0$. With this interaction as a feature, a linear rule can represent the exact boundary. A regularized fit to a finite sample need not recover that rule perfectly.


```{code-cell} ipython3
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
```


```{code-cell} ipython3
logit_pipe = Pipeline(
    [
        ("poly", PolynomialFeatures(degree=2)),
        ("logit", LogisticRegression(solver="lbfgs", max_iter=500)),
    ]
)
```


```{code-cell} ipython3
plot_boundary(logit_pipe, X, y, "Logistic Regression + quadratic features. XOR problem")
```

Logistic regression still learns a hyperplane, now in the six coordinates $1, x_1, x_2, x_1^2, x_1x_2$ and $x_2^2$. In the original two coordinates the boundary is nonlinear. The first coordinate is constant, so it adds no flexibility beyond the intercept.

In practice, explicitly building all polynomial features can be expensive. An SVM with a polynomial kernel can compute inner products in a higher-dimensional feature space without constructing those feature vectors. This can save work when there are many features, although kernel methods can be expensive when there are many samples.

## 4. Useful resources
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-4-linear-classification-and-regression-44a41b9b5220) based on this notebook
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/323890/) on Habr.com with ~ the same material. And a [lecture](https://www.youtube.com/watch?v=oTXGQ-_oqvI) on YouTube
- A nice and concise overview of linear models is given in the book ["Deep Learning"](https://www.deeplearningbook.org/) (I. Goodfellow, Y. Bengio, and A. Courville).
- Linear models are covered practically in every ML book. We recommend "Pattern Recognition and Machine Learning" (C. Bishop) and "Machine Learning: A Probabilistic Perspective" (K. Murphy).
- If you prefer a thorough overview of linear models from a statistician's viewpoint, then look at "The elements of statistical learning" (T. Hastie, R. Tibshirani, and J. Friedman).
- The book "Machine Learning in Action" (P. Harrington) will walk you through implementations of classic ML algorithms in pure Python.
- [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) library. These guys work hard on writing really clear documentation.
- Scipy 2017 [scikit-learn tutorial](https://github.com/amueller/scipy-2017-sklearn) by Alex Gramfort and Andreas Mueller.
- One more [ML course](https://github.com/diefimov/MTH594_MachineLearning) with very good materials.
- [Implementations](https://github.com/rushter/MLAlgorithms) of many ML algorithms. Search for linear regression and logistic regression.
