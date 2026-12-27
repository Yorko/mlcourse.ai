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

(topic05_part3)=

# Topic 5. Ensembles and random forest. Part 3. Feature importance

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**


Authors: [Vitaliy Radchenko](https://www.linkedin.com/in/vitaliyradchenk0/), [Yury Kashnitsky](https://yorko.github.io), and Mikalai Parshutsich. Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), Artem Gruzdev, [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Anna Shirshova](https://www.linkedin.com/in/anna-shirshova-b908458b), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


## Article outline

```{contents}
```

Which features does a random forest rely on? Global importance measures summarize the fitted model across observations. They do not, on their own, explain an individual prediction or establish causal effects.

## 1. Intuition

In this toy credit scoring tree, *Age* is the first split. Does that make it more important than *Income*?

<img src="../../_static/img/credit_scoring_toy_tree_english.png" alt="Credit scoring tree with an initial split on age">

Splits near the root affect many observations, but depth alone does not determine importance. We also need to know how much each split reduces impurity and how often the feature is used. We'll compare two methods associated with Leo Breiman's random forests: *permutation importance* and *mean decrease in impurity*.

### Permutation importance

Following [Strobl et al.](https://doi.org/10.1186/1471-2105-9-307), consider the original, unconditional permutation measure. For each tree, measure accuracy on its out-of-bag (OOB) observations. Then shuffle one feature $X_j$ among those observations and measure accuracy again, without retraining. A large drop suggests that the tree relies on that feature. The drop can also be zero or negative.

Shuffling breaks associations with the response and the other features. When predictors are correlated, a related feature can substitute for the shuffled one, or shuffling can produce unrealistic combinations. Interpret the result in the context of this model and dataset.

More formally: denote $\overline{\mathfrak{B}}^{(t)}$ as the out-of-bag sample for a tree $t$, for $t\in\{1, ..., N\}$ where $N$ is the number of trees in the ensemble. Then the permutation importance of variable $X_j$ in tree $t$ is

$${PI}^{(t)}\left(X_j\right)=\frac{\sum_{i\in\overline{\mathfrak{B}}^{(t)}}I\left(y_i=\hat{y}_i^{(t)}\right)}{\left|\overline{\mathfrak{B}}^{(t)}\right|}-\frac{\sum_{i\in\overline{\mathfrak{B}}^{(t)}}I\left(y_i=\hat{y}_{i,\pi_j}^{(t)}\right)}{\left|\overline{\mathfrak{B}}^{(t)}\right|}$$

where

- $\hat{y}_i^{(t)}=f^{(t)}(\mathbf{x}_i)$ is the predicted class for observation $i$ before permuting $X_j$
- $\hat{y}_{i, \pi_j}^{(t)}=f^{(t)}(\mathbf{x}_{i,\pi_j})$ is the predicted class for observation $i$ after permuting $X_j$
- $\mathbf{x}_{i,\pi_j}=\left(x_{i,1}, ..., x_{i,j-1},x_{\pi_j(i),j},x_{i,j+1},...,x_{i,p}\right)$
- $I(\cdot)$ is the indicator function

Note that by definition ${PI}^{(t)}=0$, if variable $X_j$ isn't in tree $t$.

Average the differences over the $N$ trees with OOB observations:

$$PI(X_j)=\frac{1}{N}\sum_{t=1}^N PI^{(t)}(X_j).$$

One scaled version divides this by $\hat{\sigma}_j/\sqrt{N}$, where $\hat{\sigma}_j$ is the sample standard deviation of the per-tree differences. This requires a nonzero standard deviation. The trees share training data, so don't interpret this ratio as a test of statistical significance. In contrast to this tree-by-tree calculation, scikit-learn's `permutation_importance` scores the whole fitted model on a supplied dataset, preferably held-out data.

## 2. Illustrating permutation importance

Suppose our toy dataset has ten observations, each with a target label `N` or `P`.

$$\begin{array}{c|cccccccccc}
  \text{Instances}, i & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & 10 \\
  \hline
  y_i & N & P & P & N & N & P & N & N & N & P \\
 \end{array}$$

We build an ensemble of 5 trees $t$, for $t\in\{1, ..., 5\}$. For each tree we get an out-of-bag sample (denoted $\overline{\mathfrak{B}}^{(t)}$ above). For example, observations 2, 4, 5, and 6 do not appear in the first bootstrap sample.

$$\begin{array}{c|c|cccccccccc}
  \text{Tree 1} & \text{Bootstrap-sample 1} & 10 & 9 & 7 & 8 & 1 & 3 & 9 & 10 & 10 & 7\\
  \hline
  \text{Tree 2} & \text{Bootstrap-sample 2} & 4 & 8 & 5 & 8 & 3 & 9 & 2 & 6 & 1 & 6\\
  \hline
  \text{Tree 3} & \text{Bootstrap-sample 3} & 6 & 2 & 6 & 10 & 2 & 10 & 3 & 6 & 5 & 1\\
  \hline
  \text{Tree 4} & \text{Bootstrap-sample 4} & 6 & 7 & 8 & 10 & 6 & 10 & 9 & 10 & 8 & 2\\
  \hline
  \text{Tree 5} & \text{Bootstrap-sample 5} & 5 & 8 & 1 & 8 & 5 & 7 & 10 & 1 & 10 & 9\\
 \end{array}$$

Thus, out-of-bag samples for each tree $t$ are

$$\begin{array}{c|cccc}
  \text{Tree}, t & \overline{\mathfrak{B}}^{(t)} \\
  \hline
  \text{Tree 1} & 2 & 4 & 5 & 6\\
  \hline
  \text{Tree 2} & 7 & 10\\
  \hline
  \text{Tree 3} & 4 & 7 & 8 & 9\\
  \hline
  \text{Tree 4} & 1 & 3 & 4 & 5\\
  \hline
  \text{Tree 5} & 2 & 3 & 4 & 6\\
  \hline
 \end{array}$$

Suppose that we have four features $X_j$, $j\in\{1, 2, 3, 4\}$ and we'd like to compute _permutation importance_ for $X_2$. First, for each out-of-bag sample we compute _accuracy_ of the model before and after permutation of the values of $X_2$.

For instance, before permutation for $\overline{\mathfrak{B}}^{(1)}$ we have

$$\begin{array}{c|cccc|cc|c}
   & X_1 & \color{red}{X_2} & X_3 & X_4 & y_i & \hat{y}_i & I\left(y_i=\hat{y}_i\right)\\
  \hline
  \textbf{2} & 1 & \color{red}2 & 11 & 101 & \textbf{P} & \textbf{P} & 1\\
  \hline
  \textbf{4} & 2 & \color{red}3 & 12 & 102 & \textbf{N} & \textbf{P} & 0\\
  \hline
  \textbf{5} & 3 & \color{red}5 & 13 & 103 & \textbf{N} & \textbf{N} & 1\\
  \hline
      \textbf{6} & 4 & \color{red}7 & 14 & 104 & \textbf{P} & \textbf{P} & 1\\
 \end{array}$$

Thus, the accuracy before permutation is $3/4=0.75$.

After permutation for $\overline{\mathfrak{B}}^{(1)}$ we have

$$\begin{array}{c|cccc|cc|c}
   & X_1 & \color{red}{X_2} & X_3 & X_4 & y_i & \hat{y}_i & I\left(y_i=\hat{y}_i\right)\\
  \hline
  \textbf{2} & 1 & \color{red}5 & 11 & 101 & \textbf{P} & \textbf{N} & 0\\
  \hline
  \textbf{4} & 2 & \color{red}7 & 12 & 102 & \textbf{N} & \textbf{P} & 0\\
  \hline
  \textbf{5} & 3 & \color{red}2 & 13 & 103 & \textbf{N} & \textbf{N} & 1\\
  \hline
      \textbf{6} & 4 & \color{red}3 & 14 & 104 & \textbf{P} & \textbf{P} & 1\\
 \end{array}$$

The accuracy after permutation is $2/4=0.50$.

For tree 1, the permutation importance of $X_2$ is therefore $0.75-0.50=0.25$. Repeat this calculation on each tree's OOB observations and average the five differences.

## 3. Random forest feature importance in scikit-learn

The `feature_importances_` attribute measures the *mean decrease in impurity*. See also [this worked example](https://medium.com/data-science/the-mathematics-of-decision-trees-random-forest-and-feature-importance-in-scikit-learn-and-spark-f2861df67e3). Each split contributes the difference between the weighted parent impurity and the sum of the weighted child impurities. Common criteria include Gini impurity for classification and mean squared error for regression.

For $K$ classes with proportions $p_k$ in a node, Gini impurity is $1-\sum_{k=1}^K p_k^2$. It ranges from zero for a pure node to $1-1/K$ for equally represented classes. For binary classification its maximum is $0.5$.

For each tree $t$, let $w_i^{(t)}$ be the fraction of the total training weight reaching node $i$, counting repeated bootstrap draws. Let $I_i^{(t)}$ be its impurity. At a split with children $L$ and $R$, calculate

$$RI_i^{(t)}=w_i^{(t)} I_i^{(t)} - w_L^{(t)} I_L^{(t)}-w_R^{(t)} I_R^{(t)}.$$

Leaves contribute zero. Sum the reductions for feature $j$ and divide by the total reduction in the tree:

$$FI_j^{(t)}=\frac{\sum_{i:\,\text{node }i\text{ splits on feature }j}RI_i^{(t)}}{\sum_i RI_i^{(t)}}.$$

Average the normalized scores over the $N$ trees with positive total reductions:

$$FI_j=\frac{1}{N}\sum_{t=1}^N FI_j^{(t)}.$$

If no tree splits, scikit-learn returns zeros. These scores are computed on the training data and can favor features with many possible splits. Let's work through the calculation on the Iris dataset.

```{code-cell} ipython3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris()
data = iris["data"]
target = iris["target"]
```


```{code-cell} ipython3
data = pd.DataFrame(data, columns=iris["feature_names"])
data.head()
```

For a binary example, encode *Iris virginica* as 1 and both other species as 0.


```{code-cell} ipython3
target = pd.Series(target).map({0: 0, 1: 0, 2: 1})
```

For reproducibility, set `random_state=17`. To keep the example manageable, use three trees with maximum depth three.


```{code-cell} ipython3
from sklearn.ensemble import RandomForestClassifier

rfc = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=17)
rfc.fit(data, target);
```

After fitting, the list of all the trees is stored in the `estimators_` attribute.


```{code-cell} ipython3
tree_list = rfc.estimators_
```

Visualize the trees:


```{code-cell} ipython3
from sklearn import tree

plt.figure(figsize=(16, 12))
tree.plot_tree(
    tree_list[0],
    filled=True,
    feature_names=iris["feature_names"],
    class_names=["Other", "Virginica"],
    node_ids=True,
);
```


```{code-cell} ipython3
plt.figure(figsize=(16, 12))
tree.plot_tree(
    tree_list[1],
    filled=True,
    feature_names=iris["feature_names"],
    class_names=["Other", "Virginica"],
    node_ids=True,
);
```


```{code-cell} ipython3
plt.figure(figsize=(8, 6))
tree.plot_tree(
    tree_list[2],
    filled=True,
    feature_names=iris["feature_names"],
    class_names=["Other", "Virginica"],
    node_ids=True,
);
```

In the first tree, `sepal length (cm)` is used at the root (node 0) and at node 8. The plots show distinct samples, but the weighted counts below include repeated bootstrap draws. Here are the two impurity reductions:

$${RI}_{{SL}_1}^{(1)}=\frac{150}{150}\cdot 0.482578 - \frac{63}{150}\cdot 0.061476 - \frac{87}{150}\cdot 0.436517 \approx 0.203578$$

$${RI}_{{SL}_2}^{(1)}=\frac{56}{150}\cdot 0.035077 - \frac{7}{150}\cdot 0.244898 - \frac{49}{150}\cdot 0 \approx 0.001667$$

All displayed values are rounded to six decimal places. Calculate totals from the unrounded values.

The same calculation gives these reductions for petal length (PL) and petal width (PW):

$${RI}_{PL}^{(1)}=0.035785$$

$${RI}_{{PW}_1}^{(1)}=0.025820$$

$${RI}_{{PW}_2}^{(1)}=0.193633$$

Here are the totals for the first tree (SL and SW denote sepal length and width):

$$\begin{array}{c|cc}
  \text{Feature}, j & \text{Total }RI_j^{(1)} & {FI}_j^{(1)}\\
  \hline
  SL & 0.205244 & 0.445716\\
  SW & 0.000000 & 0.000000\\
  PL & 0.035785 & 0.077712\\
  PW & 0.219453 & 0.476573\\
  \hline
  \sum & 0.460483 & 1.000000
 \end{array}$$

Repeat the calculation for the second and third trees, then average the scores for each feature:

$$\begin{array}{c|ccc|c}
  \text{Feature}, j & {FI}_j^{(1)}& {FI}_j^{(2)}& {FI}_j^{(3)} & {FI}_j\\
  \hline
  SL & 0.445716 & 0.000000 & 0.000000 & 0.148572\\
  SW & 0.000000 & 0.039738 & 0.000000 & 0.013246\\
  PL & 0.077712 & 0.844925 & 0.162016 & 0.361551\\
  PW & 0.476573 & 0.115337 & 0.837984 & 0.476631\\
 \end{array}$$

Let's compare our result with those stored in the `feature_importances_` attribute.


```{code-cell} ipython3
per_tree = np.array([est.feature_importances_ for est in tree_list])
np.testing.assert_allclose(per_tree.mean(axis=0), rfc.feature_importances_)
pd.DataFrame(per_tree.T, index=data.columns, columns=["Tree 1", "Tree 2", "Tree 3"]).assign(
    Forest=rfc.feature_importances_
)
```

Petal width has the highest importance in this forest.

## 4. Practical example

Let's consider the results of a survey given to visitors of hostels listed on [Booking.com](https://www.booking.com/) and [TripAdvisor.com](https://www.tripadvisor.com/). Our features here are the average ratings for different categories including service quality, room condition, value for money, etc. Our target variable is the hostel's overall rating on the website.


```{code-cell} ipython3
from sklearn.ensemble import RandomForestRegressor
```


```{code-cell} ipython3
# Prefer the local copy when running from this directory in the course repository.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "hostel_factors.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
hostel_data = pd.read_csv(DATA_PATH + "hostel_factors.csv")
features = {
    "f1": "Staff",
    "f2": "Hostel booking",
    "f3": "Check-in and check-out",
    "f4": "Room condition",
    "f5": "Shared kitchen condition",
    "f6": "Shared space condition",
    "f7": "Extra services",
    "f8": "General conditions & conveniences",
    "f9": "Value for money",
    "f10": "Customer Co-creation",
}

forest = RandomForestRegressor(n_estimators=1000, max_features=10, random_state=0)

forest.fit(hostel_data[list(features)], hostel_data["rating"])
ranking = pd.Series(forest.feature_importances_, index=features.values()).sort_values(
    ascending=False
)
print(ranking)
ranking.sort_values().plot.barh(figsize=(10, 5), title="Hostel feature importance")
plt.xlabel("Mean decrease in impurity (normalized)");
```

Staff and value for money rank highly in this fitted model. The data cover only 18 hostels, so the ranking may be sensitive to individual observations. To check whether removing a feature hurts predictions, compare models on held-out data. The ranking alone cannot show that a particular intervention will raise a hostel's overall rating.

## 5. Useful resources
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- mlcourse.ai [lecture](https://www.youtube.com/watch?v=neXJL-AqI_c) on Random Forest
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-5-ensembles-of-algorithms-and-random-forest-8e05246cbba7) based on this notebook
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/324402/) on Habr.com with approximately the same material. And a [lecture](https://youtu.be/G0DmuuFeC30) on YouTube
- Chapter 15 of the book “[Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)” by Jerome H. Friedman, Robert Tibshirani, and Trevor Hastie.
- More about practical applications of random forests and other algorithms can be found in the [official documentation](https://scikit-learn.org/stable/modules/ensemble.html) of `scikit-learn`.
- For a more in-depth discussion of variance and decorrelation of random forests, see the [original paper](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).
