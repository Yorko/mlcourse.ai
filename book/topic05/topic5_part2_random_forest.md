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

(topic05_part2)=

# Topic 5. Ensembles and random forest. Part 2. Random Forest

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**



Authors: [Vitaliy Radchenko](https://www.linkedin.com/in/vitaliyradchenk0/), and [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Anna Shirshova](https://www.linkedin.com/in/anna-shirshova-b908458b), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


## Article outline

```{contents}
```

$\DeclareMathOperator{\Var}{Var}$
$\DeclareMathOperator{\Cov}{Cov}$
$\DeclareMathOperator{\Corr}{Corr}$
$\DeclareMathOperator{\Err}{Err}$
$\DeclareMathOperator{\Bias}{Bias}$
$\DeclareMathOperator{\E}{\mathbb{E}}$

Leo Breiman's random forest builds on earlier work, including [Tin Kam Ho's random decision forests](https://ieeexplore.ieee.org/document/598994). Breiman and Adel Cutler's implementation combines [CART](https://en.wikipedia.org/wiki/Decision_tree_learning) trees, bagging, and random feature selection.

Deep trees are useful base models for bagging because they can fit complex patterns but are sensitive to small changes in the training sample. Bagging resamples *observations*. The [random subspace method](https://en.wikipedia.org/wiki/Random_subspace_method) instead selects a random subset of *features* for each model:

1. Start with $\ell$ training examples and $d$ features. Choose the number of models $L$ and a subset size $m<d$.
2. For each model, select $m$ features at random without replacement and train on those features.
3. For a new observation, apply each model to its own feature subset and combine the predictions.

## 1. Algorithm

A random forest typically redraws the feature subset **at each split**, not just once per tree. This can reduce correlation between trees that would otherwise rely on the same strong predictors.

For each tree $k=1,\dots,N$:

1. Draw a bootstrap sample $X_k$ of the training rows.
2. At each node, randomly select $m$ candidate features from the $d$ available ones. Find the best valid split among them by the chosen criterion. Scikit-learn may inspect more features if necessary to find a valid split.
3. Recurse on both children. Stop at a node if it is pure, no valid split is available, or a stopping rule such as the maximum depth has been reached.

For regression, average the tree predictions:

$$a(x) = \frac{1}{N}\sum_{k=1}^{N} b_k(x).$$

For classification, one approach is to vote on tree labels. Scikit-learn instead averages the trees' predicted class probabilities and returns the class with the highest average probability.

Traditional starting points are roughly $\sqrt{d}$ features per split for classification and $d/3$ for regression, with minimum leaf sizes of one and five, respectively. These are heuristics, not requirements. In particular, scikit-learn's regression default considers all features at each split.

## 2. Comparison with Decision Trees and Bagging


```{code-cell} ipython3
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

plt.style.use("ggplot")
plt.rcParams["figure.figsize"] = 10, 6
%config InlineBackend.figure_format = 'retina'

from sklearn.datasets import make_circles
from sklearn.ensemble import (BaggingClassifier, BaggingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
```


```{code-cell} ipython3
n_train = 150
n_test = 1000
noise = 0.1
rng = np.random.RandomState(42)


def f(x):
    x = x.ravel()
    return np.exp(-x**2) + 1.5 * np.exp(-(x - 2) ** 2)


def generate(n_samples, noise):
    X = np.sort(rng.uniform(-5, 5, n_samples)).reshape(-1, 1)
    y = f(X) + rng.normal(0, noise, n_samples)
    return X, y


X_train, y_train = generate(n_train, noise)
X_test, y_test = generate(n_test, noise)

regressors = {
    "Decision tree": DecisionTreeRegressor(random_state=42),
    "Bagged trees": BaggingRegressor(
        DecisionTreeRegressor(), n_estimators=10, random_state=42
    ),
    "Random forest": RandomForestRegressor(n_estimators=10, random_state=42),
}
for name, regressor in regressors.items():
    regressor.fit(X_train, y_train)
    predictions = regressor.predict(X_test)
    mse = np.mean((y_test - predictions) ** 2)
    plt.figure(figsize=(10, 6))
    plt.plot(X_test, f(X_test), "b", label="True function")
    plt.scatter(X_train, y_train, c="b", s=20, label="Training data")
    plt.plot(X_test, predictions, "r", lw=2, label="Prediction")
    plt.xlim(-5, 5)
    plt.title(f"{name}, test MSE = {mse:.4f}")
    plt.legend()
    plt.show()
```

Compare the **mean** squared test errors. Both ensembles use ten trees. With only one feature, a random forest cannot benefit from selecting different features at each split. The ensembles may still differ because of how their bootstrap samples are generated.

We can also look at the advantages of random forests and bagging in classification problems:


```{code-cell} ipython3
X, y = make_circles(n_samples=500, factor=0.1, noise=0.35, random_state=42)
X_train_circles, X_test_circles, y_train_circles, y_test_circles = train_test_split(
    X, y, test_size=0.2, random_state=42
)

classifiers = {
    "Decision tree": DecisionTreeClassifier(random_state=42),
    "Bagged trees": BaggingClassifier(
        DecisionTreeClassifier(), n_estimators=300, random_state=42
    ),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=42),
}
x_range = np.linspace(X.min(), X.max(), 100)
xx1, xx2 = np.meshgrid(x_range, x_range)
for name, classifier in classifiers.items():
    classifier.fit(X_train_circles, y_train_circles)
    y_hat = classifier.predict(np.c_[xx1.ravel(), xx2.ravel()]).reshape(xx1.shape)
    accuracy = classifier.score(X_test_circles, y_test_circles)
    plt.contourf(xx1, xx2, y_hat, alpha=0.2)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", alpha=0.7)
    plt.title(f"{name}, test accuracy = {accuracy:.1%}")
    plt.show()
```

The single tree has a jagged decision boundary. Averaging smooths some of these irregularities. The plots show all observations, but the reported accuracies use only the held-out points. A smooth boundary alone does not establish better generalization.

Now, let's investigate some parameters which can help us increase the model accuracy.

## 3. Parameters

The [scikit-learn library](https://scikit-learn.org/stable/) implements random forests by providing two estimators: `RandomForestClassifier` and `RandomForestRegressor`.

Here are some key parameters of [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html):

- `n_estimators` — number of trees (default 100).
- `criterion` — split quality measure, such as `"squared_error"` (default), `"absolute_error"` or `"poisson"`.
- `max_features` — number of candidate features per split. Use an integer count, a fraction, `"sqrt"` or `"log2"`. The default `1.0` considers all features, unlike the integer `1`, which requests one feature.
- `max_depth` and `max_leaf_nodes` — limits on tree depth and number of leaves (both default to `None`).
- `min_samples_split` and `min_samples_leaf` — minimum sample counts for splitting a node and for each resulting leaf (defaults 2 and 1). Fractions of the training set are also allowed.
- `min_weight_fraction_leaf` — minimum fraction of total sample weight in a leaf (default 0).
- `min_impurity_decrease` — minimum weighted decrease in impurity needed to split (default 0).
- `bootstrap` — whether to sample rows with replacement (default `True`). With `max_samples=None`, each bootstrap sample has as many draws as the training set has rows.
- `oob_score` — whether to evaluate out-of-bag predictions (default `False`). With `True`, regression uses $R^2$ and classification uses accuracy.
- `n_jobs` — parallel jobs for fitting and prediction (default `None`; `-1` uses all available processors).
- `random_state` — pass an integer for reproducibility (default `None`).
- `verbose` — controls progress messages (default 0).
- `warm_start` — when `True`, reuse the existing forest when increasing `n_estimators` and fitting again (default `False`).

[RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) differs in several respects:

- `criterion` defaults to `"gini"`; `"entropy"` and `"log_loss"` use information gain.
- `max_features` defaults to `"sqrt"`.
- `class_weight` defaults to `None`. Supply a dictionary of weights or use `"balanced"` for weights inversely proportional to class frequencies. With `"balanced_subsample"`, weights are recalculated on each bootstrap sample.

Below are the parameters which we need to pay attention to when we are building a new model:

- `n_estimators` — the number of trees in the forest;
- `criterion` — the function used to measure the quality of a split;
- `max_features` — the number of features to consider when looking for the best split;
- `min_samples_leaf` — the minimum number of samples required to be at a leaf node;
- `max_depth` — the maximum depth of the tree.

### Practice with random forests in a real problem

We'll predict customer churn using only numeric features. We report accuracy for simplicity, but most customers don't churn. Compare with a majority-class baseline and consider precision and recall for the churn class before using such a model.

```{code-cell} ipython3
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, validation_curve

# Prefer the local copy when running from this directory in the course repository.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "telecom_churn.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
df = pd.read_csv(DATA_PATH + "telecom_churn.csv")
X = df.drop(columns="Churn").select_dtypes(include="number")
y = df["Churn"].astype(int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rfc = RandomForestClassifier(random_state=42)
results = cross_val_score(rfc, X, y, cv=skf, scoring="accuracy")
print(f"Majority-class accuracy: {y.value_counts(normalize=True).max():.2%}")
print(f"CV accuracy: {results.mean():.2%}")
```

The default forest scores about 92.35%, compared with 85.51% for the majority class. Let's vary one parameter at a time, leaving the others at their defaults. A **validation curve** shows how training and validation accuracy change as we vary that parameter. The shaded bands below span one and two standard deviations across folds; they are not confidence intervals.

```{code-cell} ipython3
def plot_validation_curve(parameter, values):
    train, valid = validation_curve(
        rfc, X, y, param_name=parameter, param_range=values,
        cv=skf, scoring="accuracy", n_jobs=-1,
    )
    mean, std = valid.mean(axis=1), valid.std(axis=1)
    best = mean.argmax()
    print(f"Best CV accuracy: {mean[best]:.2%} at {parameter}={values[best]}")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(values, train.mean(axis=1), color="blue", label="Training")
    ax.plot(values, mean, color="red", label="Validation")
    for width in (1, 2):
        ax.fill_between(values, mean - width * std, mean + width * std,
                        color="gray", alpha=0.2)
    ax.set(xlabel=parameter, ylabel="Accuracy")
    ax.legend()
    plt.show()


plot_validation_curve("n_estimators", [5, 10, 15, 20, 30, 50, 75, 100])
```

As the number of trees grows, the validation curve tends to level off. Training accuracy near 100% is not proof of overfitting by itself. The gap between training and validation scores suggests checking whether regularization helps.

Let's start with `max_depth`, keeping the number of trees at 100:

```{code-cell} ipython3
plot_validation_curve("max_depth", [3, 5, 7, 9, 11, 13, 15, 17, 20, 22, 24])
```

Limiting depth prevents very fine splits. Another way to regularize a tree is to require more observations per leaf:

```{code-cell} ipython3
plot_validation_curve("min_samples_leaf", [1, 3, 5, 7, 9, 11, 13, 15, 17, 20, 22, 24])
```

Increasing `min_samples_leaf` can narrow the training–validation gap at the cost of underfitting. Compare the validation scores, not just the size of that gap.

For classification, the default number of candidate features is $\max(1,\lfloor\sqrt{d}\rfloor)$, where $d$ is the number of input features. Here that gives four. Let's check the alternatives:

```{code-cell} ipython3
plot_validation_curve("max_features", [2, 4, 6, 8, 10, 12, 14, 16])
```

These parameters can interact. Let's use `GridSearchCV` to compare combinations on the same folds:

```{code-cell} ipython3
parameters = {
    "max_features": [4, 7, 10, 13],
    "min_samples_leaf": [1, 3, 5, 7],
    "max_depth": [5, 10, 15, 20],
}
gcv = GridSearchCV(rfc, parameters, scoring="accuracy", n_jobs=-1, cv=skf, verbose=1)
gcv.fit(X, y);
```

```{code-cell} ipython3
gcv.best_params_, gcv.best_score_
```

The winning score is a model-selection result, not an independent estimate of test accuracy. For that, evaluate on untouched data or use nested cross-validation.

## 4. Variance and Decorrelation

Fix an input $x$ and consider a scalar prediction, such as a regression estimate or the probability of one class. Let $Z$ be a random training set and $T_k(x)=T(x;Z,\Theta_k)$ the prediction of tree $k$. Conditional on $Z$, the trees' random choices $\Theta_k$ (bootstrap draws and feature subsets) are independent and identically distributed.

Across repeated training sets and tree randomizations, define

$$\sigma^2(x)=\Var[T_1(x)], \qquad \rho(x)=\Corr[T_1(x),T_2(x)],$$

assuming positive variance. Both trees use the *same* training set and are evaluated at the *same* $x$. This is not the empirical correlation between two fitted trees' predictions over many different inputs.

The variance of the mean of $N$ trees includes $N$ variance terms and $N(N-1)$ ordered covariance terms:

$$\begin{aligned}
\Var[f_N(x)] &= \frac{N\sigma^2(x)+N(N-1)\rho(x)\sigma^2(x)}{N^2} \\
&= \rho(x)\sigma^2(x) + \frac{1-\rho(x)}{N}\sigma^2(x).
\end{aligned}$$

Conditional on $Z$, the covariance is zero. Unconditionally, the trees share the variation due to sampling $Z$. This explains why the variance approaches $\rho(x)\sigma^2(x)$ rather than necessarily vanishing as $N$ grows. Reducing `max_features` can reduce correlation, though it can also change the variance and bias of each tree. *The Elements of Statistical Learning* illustrates this trade-off:

![Variance of a tree and a forest as the number of candidate features changes](../../_static/img/topic5_variance_rf.png)

## 5. Bias

Averaging does not change the expected value of identically distributed tree predictions. Using the convention that bias is the expected prediction minus the true conditional mean $\mu(x)$,

$$\Bias[f_N(x)] = \E_{Z,\Theta}[f_N(x)]-\mu(x)
= \E_Z\left[\E_{\Theta_1\mid Z}[T_1(x)]\right]-\mu(x).$$

Thus the average has the same bias as a **randomized** base tree. It need not have the same bias as one unpruned tree fitted to the full dataset. Even if randomization increases squared bias, the reduction in variance can more than compensate.

## 6. Extremely Randomized Trees

Extremely Randomized Trees employ a greater degree of randomization at the cut-point choice when splitting a tree node. As in random forests, a random subset of features is used. But, instead of the search for the optimal thresholds, their values are selected at random for each possible feature, and the best one among these randomly generated thresholds is used as the best rule to split the node. This usually trades off a slight reduction in the model variance with a small increase of the bias.

In the `scikit-learn` library, there are 2 implementations of Extremely Randomized Trees: [ExtraTreesClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html#sklearn.ensemble.ExtraTreesClassifier) and [ExtraTreesRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html#sklearn.ensemble.ExtraTreesRegressor).

Scikit-learn’s extra trees use the full dataset by default (`bootstrap=False`). Compare their validation scores with those of a random forest rather than assuming that extra randomization always helps.

## 7. Similarities between Random Forest and k-Nearest Neighbors
The random forest method is similar to the nearest neighbors technique. Random forests' predictions are based on labels of alike examples from the training set. A useful similarity measure is the proportion of trees in which a pair of examples reach the same leaf. Let's prove this formally.

Consider squared-error regression with $\ell$ training examples. In this section, let $T_n(x)$ denote the leaf reached by $x$ in tree $n$, and let $c_{ni}$ count how often example $i$ appears in its bootstrap sample. With no additional sample weights, the leaf prediction is

$$b_n(x)=\sum_{i=1}^{\ell} w_n(x,x_i)y_i, \qquad
w_n(x,x_i)=\frac{c_{ni}\,\mathbf{1}\{T_n(x)=T_n(x_i)\}}
{\sum_{j=1}^{\ell} c_{nj}\,\mathbf{1}\{T_n(x)=T_n(x_j)\}}.$$

An OOB example has weight zero, even if it would reach the same leaf. Without bootstrapping, set all $c_{ni}=1$. Averaging over trees gives

$$\begin{aligned}
a(x)&=\frac{1}{N}\sum_{n=1}^N\sum_{i=1}^{\ell}w_n(x,x_i)y_i \\
&= \sum_{i=1}^{\ell}\left(\frac{1}{N}\sum_{n=1}^N w_n(x,x_i)\right)y_i.
\end{aligned}$$

Thus a random forest predicts a weighted average of training responses. Its neighborhoods are learned from the data rather than defined by a fixed distance metric.

Leaf IDs $T_1(x),\dots,T_N(x)$ can also serve as categorical features for a second model. Encode them separately per tree; their numeric ordering is meaningless. Fit the tree-based transformation inside each training fold so validation labels cannot affect it.

These new features are the result of the non-linear space splitting, and they provide information about similarity between examples. In the book *The Elements of Statistical Learning*, there is a good illustrative example that demonstrates this similarity between random forests and the k-nearest neighbors technique:

![Neighborhoods for k-nearest neighbors and a random forest](../../_static/img/topic5_knn_vs_rf.png)

## 8. Transformation of a dataset into a high-dimensional representation

Random forests are mostly used in supervised learning, but there is a way to apply them in the unsupervised setting.

Using the `scikit-learn` method [RandomTreesEmbedding](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomTreesEmbedding.html#sklearn.ensemble.RandomTreesEmbedding), we can transform our dataset into a high-dimensional, [sparse](https://en.wikipedia.org/wiki/Sparse_matrix) representation. We first build extremely randomized trees and then use the index of the leaf containing the example as a new feature.

For example, if the input appears in the first leaf, we assign $1$ as the feature value; if not, we assign $0$. This is a so-called *binary coding*. We can control the number of features and the sparseness of data by increasing or decreasing the number of trees and their depth. Nearby points often share leaf indicators, so the fraction of matching leaves defines a similarity measure.

## 9. Pros and cons of random forests

### Pros

- Forests capture nonlinear relationships and interactions, often giving a strong baseline on tabular data without extensive tuning.
- Tree splits depend mainly on feature order, so scaling numeric inputs is rarely necessary.
- Averaging can stabilize predictions. Adding trees generally gives diminishing returns rather than a guaranteed increase in accuracy.
- The implementation supports class weighting, out-of-bag estimates when bootstrapping, and feature importance measures.
- Current scikit-learn forests support missing values for common criteria, though predictive quality still depends on how and why data are missing.
- Shared leaf membership provides a way to construct similarities for clustering and outlier detection.
- Trees can be fitted and evaluated in parallel.

### Cons

- A forest is harder to interpret than one small decision tree. Standard feature importances are not p-values.
- Linear methods often work better on high-dimensional sparse data such as bag-of-words text features.
- A standard regression forest averages observed responses and cannot extrapolate beyond their range. Extreme target values can still influence leaf means.
- Forests can overfit, particularly on noisy data. More trees alone cannot undo a systematic error.
- Impurity-based importance can favor features with many possible split points. Correlated features can also distort rankings (see [this study](https://academic.oup.com/bioinformatics/article/27/14/1986/194387)).
- Large forests of deep trees can consume substantial memory.

## 10. Useful resources
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- mlcourse.ai [lecture](https://www.youtube.com/watch?v=neXJL-AqI_c) on Random Forest
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-5-ensembles-of-algorithms-and-random-forest-8e05246cbba7) based on this notebook
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/324402/) on Habr.com with approximately the same material. And a [lecture](https://youtu.be/G0DmuuFeC30) on YouTube
- Chapter 15 of the book “[Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)” by Jerome H. Friedman, Robert Tibshirani, and Trevor Hastie.
- More about practical applications of random forests and other algorithms can be found in the [official documentation](https://scikit-learn.org/stable/modules/ensemble.html) of `scikit-learn`.
- For a more in-depth discussion of variance and decorrelation of random forests, see the [original paper](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).
