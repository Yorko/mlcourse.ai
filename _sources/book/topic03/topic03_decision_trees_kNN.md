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

(topic03)=

# Topic 3. Classification, Decision Trees and k Nearest Neighbors

```{figure} /_static/img/ods_stickers.jpg
```

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), Gleb Filatov, and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

## Article outline

```{contents}
```

## 1. Introduction

Before we dive into the material for this week's article, let's talk about the kind of problem that we are going to solve and its place in the exciting field of machine learning. T. Mitchell's book "Machine Learning" (1997) gives a classic, general definition of machine learning as follows:

> A computer program is said to learn from experience E with respect to some class of tasks T and performance measure P, if its performance at tasks in T, as measured by P, improves with experience E.

In the various problem settings T, P, and E can refer to completely different things. Some of the most popular tasks T in machine learning are the following:

- classification of an instance to one of the categories based on its features;
- regression – prediction of a numerical target feature based on other features of an instance;
- clustering – identifying partitions of instances based on the features of these instances so that the members within the groups are more similar to each other than those in the other groups;
- anomaly detection – search for instances that are "greatly dissimilar" to the rest of the sample or to some group of instances;
- and so many more.

A good overview is provided in the "Machine Learning basics" chapter of ["Deep Learning"](https://www.deeplearningbook.org) (by Ian Goodfellow, Yoshua Bengio, Aaron Courville, 2016).

Experience E refers to data (we can't go anywhere without it). Machine learning algorithms can be divided into those that are trained in supervised or unsupervised manner. In unsupervised learning tasks, one has a set consisting of instances described by a set of features. In supervised learning problems, there's also a target variable, which is what we would like to be able to predict, known for each instance in a training set.

### Example
Classification and regression are supervised learning problems. For example, as a credit institution, we may want to predict loan defaults based on the data accumulated about our clients. Here, the experience E is the available training data: a set of instances (clients), a collection of features (such as age, salary, type of loan, past loan defaults, etc.) for each, and a target variable (whether they defaulted on the loan). This target variable is just a fact of loan default (1 or 0), so recall that this is a (binary) classification problem. If you were instead predicting by how much time the loan payment is overdue, this would become a regression problem.

Finally, the third term used in the definition of machine learning is a metric of the algorithm's performance evaluation P. Such metrics differ for various problems and algorithms, and we'll discuss them as we study new algorithms. For now, we'll refer to a simple metric for classification algorithms, the proportion of correct answers – accuracy – on the test set.

Let's take a look at two supervised learning problems: classification and regression.


## 2. Decision Tree

We begin our overview of classification and regression methods with one of the most popular ones – a decision tree. Decision trees are used in everyday life decisions, not just in machine learning. Flow diagrams are actually visual representations of decision trees. For example, Higher School of Economics publishes information diagrams to make the lives of its employees easier. Here is a snippet of instructions for publishing a paper on the Institution portal.

```{figure} /_static/img/topic3_hse_instruction.png
:name: topic3_hse_instruction
:width: 600px
```

In terms of machine learning, one can see it as a simple classifier that determines the appropriate form of publication (book, article, chapter of the book, preprint, publication in the "Higher School of Economics and the Media") based on the content (book, pamphlet, paper), type of journal, original publication type (scientific journal, proceedings), etc.

A decision tree is often a generalization of the experts' experience, a means of sharing knowledge of a particular process. For example, before the introduction of scalable machine learning algorithms, the credit scoring task in the banking sector was solved by experts. The decision to grant a loan was made on the basis of some intuitively (or empirically) derived rules that could be represented as a decision tree.

```{figure} /_static/img/credit_scoring_toy_tree_english.png
:name: credit_scoring_toy_tree_english.png
:width: 444px
```

In our next case, we solve a binary classification problem (approve/deny a loan) based on the "Age", "Home-ownership", "Income", and "Education" features.

To make a prediction, start at the root and follow the branch that matches each answer until you reach a leaf. In the diagram, an applicant over 40 who owns no real estate and has an income of **5,000 or less** is declined. Notice that equality follows the “No” branch of “Income > 5 K”.

A small tree makes it easy to explain a prediction. A learned tree differs from this hand-drawn example in one important way: it chooses its questions from the training data. One influential algorithm for learning classification trees, C4.5, heads the list in Wu et al., *Top 10 algorithms in data mining* (Knowledge and Information Systems, 2008, DOI: `10.1007/s10115-007-0114-2`).

### How to Build a Decision Tree

Earlier, we saw that the decision to grant a loan is made based on age, assets, income, and other variables. But what variable to look at first? Let's discuss a simple example where all the variables are binary.

In “20 Questions”, one player thinks of a celebrity and the other asks yes-or-no questions. If all candidates are equally likely, a question that divides them in half gives the most information about the person's identity. Asking “Is it Angelina Jolie?” usually rules out just one candidate.

In classification we want to guess a **label**, not identify an individual. An even split is useless if both halves have the same class proportions as the parent. How can we measure what a question tells us about the label?

#### Entropy
For $K$ possible classes with probabilities $p_1,\ldots,p_K$, Shannon entropy in bits is

$$S = -\sum_{k=1}^{K}p_k \log_2 p_k.$$

We take $0\log_2 0=0$ by continuity. At a tree node we estimate each $p_k$ by the fraction of samples in class $k$. Entropy is zero if all samples have the same label and reaches its maximum, $\log_2 K$, when all classes are equally likely.

#### Toy Example
To illustrate how entropy can help us identify good features for building a decision tree, let's look at a toy example. We will predict the color of the ball based on its position.

```{figure} /_static/img/decision_tree3.png
:name: decision_tree3
:width: 444px
```

The balls occupy positions $0$ through $19$. There are 9 blue and 11 yellow balls. If we pick one uniformly at random, the entropy of its color is

$$S_0 = -\frac{9}{20}\log_2\frac{9}{20}-\frac{11}{20}\log_2\frac{11}{20} \approx 0.993.$$

How much does knowing the answer to $x\leq 12$ tell us about the color?

```{figure} /_static/img/topic3_entropy_balls2.png
:name: topic3_entropy_balls2
```

The left group has 8 blue and 5 yellow balls, so its entropy is $S_1 = -\frac{8}{13}\log_2\frac{8}{13}-\frac{5}{13}\log_2\frac{5}{13}\approx 0.961$. The right group has 1 blue and 6 yellow balls, giving $S_2 = -\frac{1}{7}\log_2\frac{1}{7}-\frac{6}{7}\log_2\frac{6}{7}\approx 0.592$.

Both children happen to have lower entropy than the parent here. In general, one child can be more uncertain. **Information gain** measures the decrease in entropy *on average*, weighting each child by its share of the $N$ samples at the parent. If question $Q$ creates $q$ groups of sizes $N_i$ and entropies $S_i$, then

$$\mathrm{IG}(Q) = S_0 - \sum_{i=1}^{q}\frac{N_i}{N}S_i.$$

Using the unrounded entropies, we get

$$\mathrm{IG}(x \leq 12) = S_0 - \frac{13}{20}S_1 - \frac{7}{20}S_2 \approx 0.161\text{ bits}.$$

This is the largest gain among the 19 possible cuts between adjacent balls. Let's keep splitting until every group contains just one color.

```{figure} /_static/img/topic3_credit_scoring_entropy.png
:name: topic3_credit_scoring_entropy
```

The right group needs just one more split, at $x\leq 18$. On the left, successively choosing the largest gain gives splits at $x\leq 8$, $x\leq 4$ and $x\leq 0$. Each leaf now contains just one color and has entropy zero.

The resulting tree classifies all 20 training balls correctly. That alone tells us little about new balls. If some labels are noisy, a smaller tree might generalize better.

### Tree-building Algorithm

Count the color changes from left to right. There are five, so we need at least six intervals of constant color. Each threshold split adds one interval. The diagram therefore uses the fewest possible splits (five), but its longest path asks **four** questions. Can we do better on depth?

Yes. Split first at $x\leq 8$, then at $x\leq 4$ on the left and $x\leq 12$ on the right. The two remaining mixed intervals need just one more question each ($x\leq 0$ and $x\leq 18$, respectively). This tree has depth three, the minimum because a binary tree of depth two has at most four leaves.

This illustrates the trade-off in **greedy** learning: the best immediate split need not give the shallowest tree. ID3 uses information gain. C4.5 first filters out splits with too little gain, then compares the remaining splits by *gain ratio*: information gain divided by the entropy of the branch probabilities. This helps counter the preference of information gain for features with many distinct values. Scikit-learn builds binary trees with a CART-style algorithm. Here is the idea in pseudocode:

```text
build(samples):
    if the node is pure, a stopping rule applies, or no split is valid:
        return a leaf predicting the most frequent class
    choose the split with the largest weighted impurity decrease
    partition samples into left and right using that split
    return a node with that split and children build(left), build(right)
```

### Other Quality Criteria for Splits in Classification Problems

We can replace entropy in the split calculation with another measure of node impurity. Two examples are:

- **Gini impurity**: $G = 1-\sum_k p_k^2$. This is the probability that two labels drawn independently from the node's class distribution differ.
- **Misclassification error**: $E = 1-\max_k p_k$. This is the fraction of errors if we predict the most common class throughout the node.

We want to **minimize** the weighted average impurity of the children, or equivalently maximize the decrease from the parent. Misclassification error can miss improvements: if both children keep the same majority class as the parent, the weighted error does not change, even when their class proportions differ.

For two classes, write $p$ for the probability of the positive class and $1-p$ for the other probability. Then

$$S = -p\log_2 p -(1-p)\log_2(1-p),$$

$$G = 1-p^2-(1-p)^2 = 2p(1-p).$$

Entropy peaks at 1 bit and Gini impurity at 0.5, both at $p=0.5$. Doubling Gini impurity makes the shapes easier to compare. The curves look similar, but entropy changes more sharply near the endpoints and the two criteria can select different splits.

```{code-cell} ipython3
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

sns.set_theme()
```

```{code-cell} ipython3
p = np.linspace(0, 1, 101)
gini = 2 * p * (1 - p)
error = np.minimum(p, 1 - p)
# At the two pure nodes entropy is zero. Only take logs in the interior.
entropy = np.zeros_like(p)
q = p[1:-1]
entropy[1:-1] = -q * np.log2(q) - (1 - q) * np.log2(1 - q)

plt.figure(figsize=(7, 4))
plt.plot(p, gini, label="Gini")
plt.plot(p, 2 * gini, label="2 × Gini")
plt.plot(p, entropy, label="Entropy")
plt.plot(p, error, label="Error")
plt.plot(p, 2 * error, label="2 × error")
plt.xlabel("Positive class probability p")
plt.ylabel("Impurity")
plt.legend();

```

#### Example
Let's consider fitting a decision tree to some synthetic data. We will generate samples from two classes, both normal distributions but with different means.


```{code-cell} ipython3
rng = np.random.RandomState(17)
train_data = np.r_[rng.normal(size=(100, 2)), rng.normal(loc=2, size=(100, 2))]
train_labels = np.repeat([0, 1], 100)

```

The red and yellow points overlap. For equally likely classes with these means, $(0,0)$ and $(2,2)$, and the same identity covariance matrix, the best rule for minimizing the probability of error is to pick the closer mean. Equating the squared distances gives the straight line $x_1+x_2=2$. Even this optimal boundary will misclassify some points.


```{code-cell} ipython3
plt.figure(figsize=(10, 8))
plt.scatter(
    train_data[:, 0],
    train_data[:, 1],
    c=train_labels,
    s=100,
    cmap="autumn",
    edgecolors="black",
    linewidth=1.5,
)
plt.plot(range(-2, 5), range(4, -3, -1));
```

How closely can a tree approximate this diagonal line using only horizontal and vertical cuts? We'll limit it to three questions per path with `max_depth=3`.


```{code-cell} ipython3
from sklearn.tree import DecisionTreeClassifier, plot_tree


def get_grid(data, resolution=400):
    # Keep the number of predictions fixed even if the feature ranges grow.
    low = data.min(axis=0) - 1
    high = data.max(axis=0) + 1
    return np.meshgrid(
        np.linspace(low[0], high[0], resolution),
        np.linspace(low[1], high[1], resolution),
    )

clf_tree = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=17)

# training the tree
clf_tree.fit(train_data, train_labels)

# some code to depict separating surface
xx, yy = get_grid(train_data)
predicted = clf_tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.pcolormesh(xx, yy, predicted, cmap="autumn")
plt.scatter(
    train_data[:, 0],
    train_data[:, 1],
    c=train_labels,
    s=100,
    cmap="autumn",
    edgecolors="black",
    linewidth=1.5,
);
```

The tree divides the plane into eight rectangles, one per leaf. Adjacent rectangles may have the same predicted class, so not every cut is visible in the color plot. Let's display the fitted tree itself.

```{code-cell} ipython3
def show_tree(tree, feature_names, max_depth=None):
    plt.figure(figsize=(15, 7))
    plot_tree(tree, feature_names=list(feature_names), filled=True, max_depth=max_depth)
    plt.show()


show_tree(clf_tree, ["x1", "x2"])
```

#### How can we "read" such a tree?

The root contains 100 examples of each class, so $S=1$ bit. Its first question is $x_2\leq 1.211$ (rounded). Follow the left branch for “yes” and the right branch for “no”. The `value` entries count samples of classes 0 and 1, respectively. Orange indicates a majority of class 0, blue a majority of class 1, and a darker shade means a purer node. A tie is white; scikit-learn predicts the first class in `classes_` in a tie.

### How a Decision Tree Works with Numerical Features

With a numerical feature such as age, there are infinitely many possible thresholds, but only finitely many ways to partition the training samples. For example, if the sorted ages jump from 38 to 49, any test $\text{Age}\leq t$ with $38\leq t<49$ gives the same partition. Scikit-learn's default splitter considers midpoints between successive distinct values at the current node, subject to constraints such as minimum leaf size.

Let's consider an example. Suppose we have the following dataset:


```{code-cell} ipython3
data = pd.DataFrame(
    {
        "Age": [17, 64, 18, 20, 38, 49, 55, 25, 29, 31, 33],
        "Loan Default": [1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
    }
)
data
```

Let's sort it by age in ascending order.


```{code-cell} ipython3
data.sort_values("Age")
```


```{code-cell} ipython3
age_tree = DecisionTreeClassifier(random_state=17)
age_tree.fit(data[["Age"]], data["Loan Default"])
show_tree(age_tree, ["Age"])
```

The fitted tree uses thresholds of 43.5, 19, 22.5, 30 and 32 years. These five midpoints correspond to the five changes in the sorted labels. For instance, the 38-year-old defaulted and the 49-year-old did not. A cut at 17.5 would separate two customers who both defaulted. A cut at 19 keeps them together in a pure leaf.

Let's consider a more complex example by adding the "Salary" variable (in the thousands of dollars per year).


```{code-cell} ipython3
data2 = data.assign(Salary=[25, 80, 22, 36, 37, 59, 74, 70, 33, 102, 88])
data2

```


The label changes five times when sorted by age and seven times when sorted by salary. Which feature will the tree use first?

```{code-cell} ipython3
data2.sort_values("Salary")
```


```{code-cell} ipython3
age_sal_tree = DecisionTreeClassifier(random_state=17)
age_sal_tree.fit(data2[["Age", "Salary"]], data2["Loan Default"])
show_tree(age_sal_tree, ["Age", "Salary"])
```

The default criterion is Gini impurity. The tree starts at age 43.5, then splits the younger group at a salary of 95. Further down it uses age 22.5 and salary 30.5. Why 30.5 when 33 lies between 25 and 36 in the salary column? By then, only ages 17, 18 and 20 remain at that node. Their sorted salaries are 22, 25 and 36, so the midpoint between 25 and 36 is a candidate **there**, but not at the root.

For comparison, let's score two salary splits at the **root** using *entropy*. With six defaults and five repayments, $S_0\approx 0.994$ bits.

- **Salary $\leq 34.5$**: the left child contains three defaults. The right has three defaults and five repayments, with entropy about 0.954. The gain is $S_0-\frac{8}{11}S_{\mathrm{right}}\approx 0.300$ bits.
- **Salary $\leq 95$**: the left child has six defaults and four repayments, with entropy about 0.971. The right child contains one repayment. The gain is $S_0-\frac{10}{11}S_{\mathrm{left}}\approx 0.111$ bits.

Both splits create a pure child, but the first isolates more samples. The tree evaluates splits afresh at each node. This differs from [discretizing a continuous variable in advance](https://brandewinder.com/2013/05/26/Discretizing-a-continuous-variable-using-Entropy/).

### Crucial Tree Parameters

An unrestricted classification tree can keep splitting until all leaves are pure or no valid split remains. A pure leaf may contain many samples. Conversely, identical feature vectors with different labels cannot be separated by any number of splits.

A very deep tree may learn accidents of the training sample. For example, suppose the only four applicants wearing green trousers all defaulted. Would we expect that rule to work on new customers? The narrow strips in the picture below show how a tree can fit individual observations.

```{figure} /_static/img/topic3_tree_border_overfitting.png
:name: topic3_tree_border_overfitting
```

We can limit growth in advance or **prune** a large tree after fitting it. For example, cost-complexity pruning penalizes the number of leaves; we can choose the penalty by cross-validation. Random forests often take a different approach: they average predictions from many deep, randomized trees to reduce variability.

### Class DecisionTreeClassifier in Scikit-learn
The main parameters of the [`sklearn.tree.DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) class are:

- `max_depth` – the maximum depth of the tree;
- `max_features` – how many features to sample when looking for a split at each node. The default `None` considers all features. The search can inspect more if needed to find a valid split;
- `min_samples_leaf` – the minimum number of samples in a leaf. This parameter prevents creating trees where any leaf would have only a few members.

The parameters of the tree need to be set depending on input data, and it is usually done by means of *cross-validation*, more on this below.

### Decision Tree in a Regression Problem

For regression with squared error, a leaf predicts the **mean** of its training targets. For a node with $\ell$ samples, let $\bar y=\frac{1}{\ell}\sum_{i=1}^{\ell}y_i$. Its impurity is the mean squared deviation from that prediction:

$$D = \frac{1}{\ell}\sum_{i=1}^{\ell}(y_i-\bar y)^2.$$

This uses $\ell$, not $\ell-1$: we're measuring training loss, not estimating a population variance without bias. As in classification, we choose the split that minimizes the sample-size-weighted average of the children's impurities.

#### Example
Let's sample $x$ uniformly from $[-5,5)$ and generate $y=f(x)+\varepsilon$, where $f(x)=e^{-x^2}+1.5e^{-(x-2)^2}$ and the noise is independent and normally distributed with mean zero and standard deviation 0.1. We'll evaluate the tree on a separate noisy test sample.


```{code-cell} ipython3
n_train = 150
n_test = 1000
noise = 0.1


def f(x):
    x = x.ravel()
    return np.exp(-(x ** 2)) + 1.5 * np.exp(-((x - 2) ** 2))


def generate(n_samples, noise, rng):
    X = np.sort(rng.uniform(-5, 5, n_samples))[:, None]
    y = f(X) + rng.normal(0, noise, n_samples)
    return X, y


rng = np.random.default_rng(17)
X_train, y_train = generate(n_train, noise, rng)
X_test, y_test = generate(n_test, noise, rng)

from sklearn.tree import DecisionTreeRegressor

reg_tree = DecisionTreeRegressor(max_depth=5, random_state=17)

reg_tree.fit(X_train, y_train)
reg_tree_pred = reg_tree.predict(X_test)

plt.figure(figsize=(10, 6))
plt.plot(X_test, f(X_test), "b", label="True function")
plt.scatter(X_train, y_train, c="b", s=20, label="Training data")
plt.step(X_test.ravel(), reg_tree_pred, where="mid", color="g", lw=2, label="Tree")
plt.xlim([-5, 5])
plt.legend()
mse = np.mean((y_test - reg_tree_pred) ** 2)
plt.title(f"Decision tree regressor, test MSE = {mse:.3f}")

plt.show()
```

We see that the decision tree approximates the data with a piecewise constant function.

## 3. Nearest Neighbors Method

*The nearest neighbors method* (k-Nearest Neighbors, or k-NN) is another very popular classification method that is also sometimes used in regression problems. This, like decision trees, is one of the most comprehensible approaches to classification. The underlying intuition is that you look like your neighbors. More formally, the method follows the compactness hypothesis: if the distance between the examples is measured well enough, then similar examples are much more likely to belong to the same class.

Imagine classifying the green ball by the positions of the colored balls in this photograph. With $k=1$ and distance measured between centers in the image, its nearest neighbor is blue.

```{figure} /_static/img/kNN.png
:name: kNN
```

For another example, if you do not know how to tag a Bluetooth-headset on an online listing, you can find 5 similar headsets, and, if 4 of them are tagged as "accessories" and only 1 as "Technology", then you will also  label it under "accessories".

For uniform-weight k-NN classification, the simplest implementation works as follows:

1. Compute the distance from the query point to each training point.
2. Select the $k$ training points with the smallest distances.
3. Predict the most frequent class among those neighbors. A tie needs a tie-breaking rule, even for odd $k$ if there are more than two classes.

For regression, replace the vote by the mean of the neighbors' target values. We can also weight closer neighbors more heavily in either task.

This is called *lazy learning*: training stores the samples and may build a search index, but the prediction rule is evaluated locally for each query. A decision tree does much more work up front and needs only one path through the tree at prediction time.

There is a precise sense in which k-NN can approach the lowest possible classification error (the *Bayes error*). For independent, identically distributed samples in finite-dimensional Euclidean space, let the sample size $n$ grow and choose $k$ so that $k\to\infty$ but $k/n\to 0$. The growing vote averages out noise while the neighborhood stays local. This result does **not** say that a fixed choice such as $k=1$ is always optimal.

### Nearest Neighbors Method in Real Applications
- k-NN can serve as a good starting point (baseline) in some cases;
- In Kaggle competitions, k-NN is often used for the construction of meta-features (i.e. k-NN predictions as input to other models) or for stacking/blending;
- The nearest neighbors method extends to other tasks like recommendation systems. The initial decision could be a recommendation of a product (or service) that is popular among the *closest neighbors* of the person for whom we want to make a recommendation;
- In practice, on large datasets, approximate methods of search are often used for nearest neighbors. There are a number of open source libraries that implement such algorithms; check out Spotify's library [Annoy](https://github.com/spotify/annoy).

The quality of classification/regression with k-NN depends on several parameters:

- The number of neighbors $k$.
- The distance measure. With Euclidean distance, salary in dollars can overwhelm age in years. Standardizing continuous features often helps, but the appropriate scale depends on the task. For categorical data, a measure such as Hamming distance compares mismatches instead.
- Weights of neighbors (each neighbor may contribute different weights; for example, the further the sample, the lower the weight).

### Class `KNeighborsClassifier` in Scikit-learn
The main parameters of `sklearn.neighbors.KNeighborsClassifier` are:

- `n_neighbors`: the number $k$ of neighbors to use.
- `weights`: `uniform` for equal votes, `distance` for inverse-distance weights, or a custom function. With `distance`, if any selected neighbors are exact matches, only those matches vote.
- `algorithm`: `brute` scans the training set; `ball_tree` and `kd_tree` organize points into regions that can be skipped during search. `auto` chooses a method based on the data and settings.
- `leaf_size`: controls the size of the leaves in a ball tree or k-d tree and affects memory use and search time.
- `metric`: for example, `manhattan`, `euclidean`, `chebyshev`, or the default `minkowski` with `p=2` (Euclidean distance).

## 4. Choosing Model Parameters and Cross-Validation

We want to know how well our model will *generalize* to unseen data. When comparing hyperparameters, reserve a final **holdout** (test set) and use only the remaining training data for model selection. We can either split that training data once into training and validation subsets or use cross-validation.

```{figure} /_static/img/cross_validation.png
:name: cross_validation.png
```

In $K$-fold cross-validation, divide the training data into $K$ folds. Fit a fresh model on $K-1$ folds (white) and score it on the remaining fold (orange). Repeat so that each fold serves as validation data once, then average the $K$ scores. Fit preprocessing steps such as scaling on the training portion of each fold, too.

This reduces dependence on a single validation split at the cost of fitting each candidate $K$ times. The best validation score can be optimistic because we used it to select the hyperparameters. Refit the chosen model on all training data before evaluating it on the untouched holdout. For grouped or time-ordered observations, use splits that respect those groups or time boundaries.

Cross-validation is a very important technique in machine learning and can also be applied in statistics and econometrics. It helps with hyperparameter tuning, model comparison, feature evaluation, etc. More details can be found [here](https://sebastianraschka.com/blog/2016/model-evaluation-selection-part1.html) (blog post by Sebastian Raschka) or in any classic textbook on machine (statistical) learning.

## 5. Application Examples and Complex Cases

### Decision trees and nearest neighbors method in a customer churn prediction task

We'll predict whether a customer leaves the telecom company. To reproduce the original 18-feature example, we omit `State` and encode both plans as 1 for “Yes” and 0 for “No”. This simple baseline treats `Area code` as a number. The numerical distance between codes has no geographic meaning, so one-hot encoding or dropping that feature would be worth trying, especially for k-NN.

```{code-cell} ipython3
from pathlib import Path

# Use the repository copy when running from the topic directory.
DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
local_csv = Path("../../../data/telecom_churn.csv")
df = pd.read_csv(local_csv if local_csv.is_file() else DATA_PATH + "telecom_churn.csv")
df.isna().sum()
```

There are no missing values in this dataset. Let's separate the target and check the encoded features.

```{code-cell} ipython3
y = df.pop("Churn").astype(int)
df = df.drop(columns="State")
for column in ["International plan", "Voice mail plan"]:
    df[column] = df[column].map({"No": 0, "Yes": 1})
df.head()
```

We'll reserve 30% for final evaluation. As starting points, take a tree of depth at most five and k-NN with ten neighbors. We put the scaler **inside** a pipeline so that each fold learns its own means and standard deviations without seeing the validation rows. The tree doesn't need scaling.

```{code-cell} ipython3
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_holdout, y_train, y_holdout = train_test_split(
    df, y, test_size=0.3, random_state=17
)

tree = DecisionTreeClassifier(max_depth=5, random_state=17)
knn_pipe = Pipeline(
    [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=10))]
)
```

Compare their mean five-fold validation accuracies. For classifiers with a binary or multiclass target, `cv=5` uses stratified folds by default, keeping class proportions similar across folds.

```{code-cell} ipython3
tree_cv = cross_val_score(tree, X_train, y_train, cv=5).mean()
knn_cv = cross_val_score(knn_pipe, X_train, y_train, cv=5).mean()
print(f"Tree: {tree_cv:.1%}, k-NN: {knn_cv:.1%}")
```

Let's tune the tree. For each combination of `max_depth` and `max_features`, `GridSearchCV` runs five-fold cross-validation and records the mean accuracy. It then selects the combination with the highest mean.


```{code-cell} ipython3
tree_params = {"max_depth": range(1, 11), "max_features": range(4, 19)}
tree_grid = GridSearchCV(tree, tree_params, cv=5, n_jobs=-1)
tree_grid.fit(X_train, y_train)
tree_grid.best_params_, tree_grid.best_score_
```

By default, `GridSearchCV` refits the winning configuration on the full training set. Let's draw just the first few levels of that tree. `max_depth` in `show_tree` limits the **display**, not the fitted model.

```{code-cell} ipython3
show_tree(tree_grid.best_estimator_, df.columns, max_depth=2)
```

Now, let's tune the number of neighbors $k$ for k-NN:


```{code-cell} ipython3
knn_params = {"knn__n_neighbors": range(1, 11)}
knn_grid = GridSearchCV(knn_pipe, knn_params, cv=5, n_jobs=-1)
knn_grid.fit(X_train, y_train)
knn_grid.best_params_, knn_grid.best_score_
```

How much can we gain by combining trees? A random forest averages the class probabilities predicted by many randomized trees. We'll first score a 100-tree forest, then tune it. This is the most expensive search here: 90 combinations, each fitted on five folds. We parallelize the search rather than also parallelizing each fit.

```{code-cell} ipython3
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(n_estimators=100, random_state=17)
forest_cv = cross_val_score(forest, X_train, y_train, cv=5).mean()
print(f"Forest before tuning: {forest_cv:.1%}")
```

```{code-cell} ipython3
forest_params = {"max_depth": range(6, 12), "max_features": range(4, 19)}
forest_grid = GridSearchCV(forest, forest_params, cv=5, n_jobs=-1)
forest_grid.fit(X_train, y_train)
forest_grid.best_params_, forest_grid.best_score_
```

Now evaluate the models on the same holdout. Since churn is uncommon, also check how often we'd be right if we always predicted the most common training label.

```{code-cell} ipython3
majority = y_train.mode().iloc[0]
print(f"Majority-class holdout accuracy: {(y_holdout == majority).mean():.1%}")

churn_models = {
    "Tree (depth 5)": (tree.fit(X_train, y_train), tree_cv),
    "10-NN (scaled)": (knn_pipe.fit(X_train, y_train), knn_cv),
    "Forest (untuned)": (forest.fit(X_train, y_train), forest_cv),
    "Tuned tree": (tree_grid, tree_grid.best_score_),
    "Tuned k-NN": (knn_grid, knn_grid.best_score_),
    "Tuned forest": (forest_grid, forest_grid.best_score_),
}


def accuracy_table(models, X_test, y_test):
    scores = {
        name: (cv, accuracy_score(y_test, model.predict(X_test)))
        for name, (model, cv) in models.items()
    }
    return pd.DataFrame.from_dict(scores, orient="index", columns=["CV", "Holdout"])


accuracy_table(churn_models, X_holdout, y_holdout).round(3)
```

The tuned tree gets about 95% of the holdout cases right, compared with about 89% for k-NN. The forest improves only slightly on the tree here. The majority-class baseline already achieves 86.7% without identifying a single customer who leaves. If the goal is to contact likely churners, we should also check what fraction of churners we identify (recall) and what fraction of those we flag actually leave (precision).

### Complex Case for Decision Trees

Draw integer coordinates from 0 to 29 and discard points on the diagonal. Color a point yellow ($+1$) if $x_1>x_2$ and red ($-1$) otherwise. A straight line separates the two classes perfectly.


```{code-cell} ipython3
def form_linearly_separable_data(n=500, random_seed=17):
    rng = np.random.default_rng(random_seed)
    points = rng.integers(0, 30, size=(n, 2))
    points = points[points[:, 0] != points[:, 1]]
    return points, np.sign(points[:, 0] - points[:, 1])

X, y = form_linearly_separable_data()

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="autumn", edgecolors="black");
```

A tree can only split along one axis at a time. To approximate $x_1=x_2$, it builds a staircase of horizontal and vertical segments. Outside the observed range it cannot continue the diagonal pattern.


```{code-cell} ipython3
tree = DecisionTreeClassifier(random_state=17).fit(X, y)

xx, yy = get_grid(X)
predicted = tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.pcolormesh(xx, yy, predicted, cmap="autumn")
plt.scatter(
    X[:, 0], X[:, 1], c=y, s=100, cmap="autumn", edgecolors="black", linewidth=1.5
)
plt.title(f"Decision tree: depth {tree.get_depth()}, {tree.get_n_leaves()} leaves");
```

Here are the upper levels. If we added the feature $x_1-x_2$, a single split at zero would suffice.

```{code-cell} ipython3
show_tree(tree, ["x1", "x2"], max_depth=2)
```

Compare the tree's boundary with that of a one-nearest-neighbor classifier. The latter follows the local arrangement of the points. These plots show the shape of each rule, not an estimate of test accuracy.

```{code-cell} ipython3
knn = KNeighborsClassifier(n_neighbors=1).fit(X, y)

xx, yy = get_grid(X)
predicted = knn.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.pcolormesh(xx, yy, predicted, cmap="autumn")
plt.scatter(
    X[:, 0], X[:, 1], c=y, s=100, cmap="autumn", edgecolors="black", linewidth=1.5
)
plt.title("One nearest neighbor");
```

### Decision Trees and k-NN for Handwritten Digit Recognition

We'll use scikit-learn's `load_digits`, a subset of the UCI optical recognition dataset, **not MNIST**. Each image is an $8\times8$ array of pixel intensities from 0 to 16. Flattening it produces 64 features. Let's reconstruct the first image and plot four examples.

```{code-cell} ipython3
from sklearn.datasets import load_digits

data = load_digits()
X, y = data.data, data.target

X[0, :].reshape([8, 8])
```


```{code-cell} ipython3
fig, axes = plt.subplots(1, 4, figsize=(10, 3))
for i, ax in enumerate(axes):
    ax.imshow(data.images[i], cmap="gray", vmin=0, vmax=16)
    ax.set_title(f"Label: {y[i]}")
    ax.axis("off")
```

As before, we'll set aside 30% for final evaluation and use five-fold cross-validation on the rest.

```{code-cell} ipython3
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.3, random_state=17
)
```

Let's start with the same depth-five tree and standardized ten-neighbor pipeline we used for churn.

```{code-cell} ipython3
tree = DecisionTreeClassifier(max_depth=5, random_state=17)
knn_pipe = Pipeline(
    [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=10))]
)
tree_cv = cross_val_score(tree, X_train, y_train, cv=5).mean()
knn_cv = cross_val_score(knn_pipe, X_train, y_train, cv=5).mean()
print(f"Tree: {tree_cv:.1%}, k-NN: {knn_cv:.1%}")
```

Can we close the gap by tuning the tree? We have 64 features now, so we'll expand the search.

```{code-cell} ipython3
tree_params = {
    "max_depth": [1, 2, 3, 5, 10, 20, 25, 30, 40, 50, 64],
    "max_features": [1, 2, 3, 5, 10, 20, 30, 50, 64],
}

tree_grid = GridSearchCV(tree, tree_params, cv=5, n_jobs=-1)
tree_grid.fit(X_train, y_train)
tree_grid.best_params_, tree_grid.best_score_
```

We'll try two more models: one nearest neighbor on raw pixels and a 100-tree random forest. All pixels share the same intensity scale. Standardizing would give more weight to low-variance pixels, including those near the edges. Since we're changing both $k$ and scaling, this comparison alone cannot tell us which change matters more.

```{code-cell} ipython3
one_nn = KNeighborsClassifier(n_neighbors=1)
forest = RandomForestClassifier(n_estimators=100, random_state=17)
one_nn_cv = cross_val_score(one_nn, X_train, y_train, cv=5).mean()
forest_cv = cross_val_score(forest, X_train, y_train, cv=5).mean()
```

Let's compare all five models. The CV column is the mean validation accuracy, not training accuracy. Only the tree went through a grid search.

```{code-cell} ipython3
digit_models = {
    "Tree (depth 5)": (tree.fit(X_train, y_train), tree_cv),
    "10-NN (scaled)": (knn_pipe.fit(X_train, y_train), knn_cv),
    "Tuned tree": (tree_grid, tree_grid.best_score_),
    "1-NN (raw pixels)": (one_nn.fit(X_train, y_train), one_nn_cv),
    "Forest": (forest.fit(X_train, y_train), forest_cv),
}
accuracy_table(digit_models, X_holdout, y_holdout).round(3)
```

Here 1-NN gets about 98% of the holdout digits right. Unlike the churn example, nearest neighbors outperform the tuned tree. It pays to try simple models before investing in a more elaborate one.

### Complex Case for the Nearest Neighbors Method
Let's construct an extreme example. The first feature is $x_1=0.3y$ for $y\in\{-1,1\}$. The other 99 features are independent uniform noise. The sign of just one feature gives the answer, but how well will Euclidean distance pick it out?

```{code-cell} ipython3
def form_noisy_data(n_obj=1000, n_feat=100, random_seed=17):
    rng = np.random.default_rng(random_seed)
    y = rng.choice([-1, 1], size=n_obj)
    x_other = rng.random(size=(n_obj, n_feat - 1))
    return np.column_stack((0.3 * y, x_other)), y

X, y = form_noisy_data()
```

We'll choose $k$ from a validation curve computed on the training data alone. The largest value we try is 500: each training fold has $700\times 4/5=560$ examples, so all candidates are valid.

```{code-cell} ipython3
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.3, random_state=17
)
neighbor_counts = [1, 2, 3, 5] + list(range(50, 550, 50))
knn_grid = GridSearchCV(knn_pipe, {"knn__n_neighbors": neighbor_counts}, cv=5)
knn_grid.fit(X_train, y_train)

plt.plot(neighbor_counts, knn_grid.cv_results_["mean_test_score"], marker="o")
plt.xlabel("Number of neighbors")
plt.ylabel("Mean validation accuracy")
plt.title("One informative feature and 99 noise features")
plt.show()
print("Best k:", knn_grid.best_params_["knn__n_neighbors"])
```

Now compare the selected model with a tree limited to a single split (a *decision stump*).

```{code-cell} ipython3
tree = DecisionTreeClassifier(random_state=17, max_depth=1)
tree_cv = cross_val_score(tree, X_train, y_train, cv=5).mean()
noisy_models = {
    "Tuned k-NN": (knn_grid, knn_grid.best_score_),
    "Decision stump": (tree.fit(X_train, y_train), tree_cv),
}
accuracy_table(noisy_models, X_holdout, y_holdout).round(3)
```

The stump gets every example right by splitting at zero. For k-NN, standardizing makes the scales comparable but doesn't tell the model which features matter. Differences across 99 noise coordinates can outweigh the signal from one coordinate. Voting over more neighbors helps at first, but when $k$ approaches the training size the vote becomes less local.

## 6. Pros and Cons of Decision Trees and the Nearest Neighbors Method

### Decision trees

Pros:
- Small trees are easy to visualize. We can explain a prediction by tracing a single path.
- Prediction takes one comparison per level. The tree can capture interactions without requiring us to specify them in advance.
- Numerical features need no scaling. Some implementations support categorical splits directly; scikit-learn's `DecisionTreeClassifier` needs numerical input, so encode nominal categories first.

Cons:

- Small changes in the training data can change a high-level split and much of the tree below it. Averaging many trees can reduce this instability.
- Axis-aligned splits can require many steps to approximate even a simple diagonal boundary.
- Deep trees can overfit. Limit depth, set a minimum leaf size or prune.
- Finding a smallest consistent decision tree is NP-hard in general. Greedy splitting does not guarantee a globally optimal tree.
- Missing-value support depends on the implementation and settings. Scikit-learn's default decision tree splitter can learn which way to route missing numerical values.
- Ordinary regression trees predict a constant in each leaf and cannot extrapolate a trend. In one dimension, predictions are constant beyond each end of the training range, but the two constants need not agree. In higher dimensions the other features can still change the prediction.

### The nearest neighbors method

Pros:
- A simple baseline for classification, regression, or recommendation.
- We can adapt the distance measure to the task.
- For small $k$, we can inspect the examples that contributed to a prediction.

Cons:

- Storing the training data can be expensive, and searching it for each query can be much slower than following a path through a tree.
- Results depend on scaling, the distance measure, and the relevance of individual features.
- Small $k$ can make predictions sensitive to noise. Very large $k$ can blur genuine local differences. Cross-validation helps choose a compromise.

- As a rule, it does not work well when there are a lot of features due to the "curse of dimensionality". Professor Pedro Domingos, a well-known member in the ML community, talks about it [here](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf) in his popular paper, "A Few Useful Things to Know about Machine Learning"; also "the curse of dimensionality" is described in the Deep Learning book in [this chapter](https://www.deeplearningbook.org/contents/ml.html).

This is a lot of information, but, hopefully, this article will be a great reference for you for a long time :)

## 7. Useful resources
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- The two-part {ref}`video lecture on decision trees <videolecture03>`
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-3-classification-decision-trees-and-k-nearest-neighbors-8613c6b6d2cd) based on this notebook
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/322534/) on Habrahabr with ~ the same material. And a [lecture](https://www.youtube.com/watch?v=p9Hny3Cs6rk) on YouTube
- Decision trees and k Nearest Neighbors are covered practically in every ML book. We recommend “Pattern Recognition and Machine Learning” (C. Bishop) and “Machine Learning: A Probabilistic Perspective” (K. Murphy).
- The book “Machine Learning in Action” (P. Harrington) will walk you through implementations of classic ML algorithms in pure Python.
- Scikit-learn user guides on [decision trees](https://scikit-learn.org/stable/modules/tree.html) and [nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html).
- Scipy 2017 [scikit-learn tutorial](https://github.com/amueller/scipy-2017-sklearn) by Alex Gramfort and Andreas Mueller.
- One more [ML course](https://github.com/diefimov/MTH594_MachineLearning) with very good materials.
- [Implementations](https://github.com/rushter/MLAlgorithms) of many ML algorithms. Good to search for decision trees and k-NN.
