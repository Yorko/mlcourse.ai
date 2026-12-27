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

(topic07)=

# Topic 7. Unsupervised learning: PCA and clustering

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Sergey Korolev](https://www.linkedin.com/in/sokorolev/), Software Engineer at Snap Inc. <br>
Translated and edited by [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Anna Golovchenko](https://www.linkedin.com/in/anna-golovchenko-b0ba5a112/), [Eugene Mashkin](https://www.linkedin.com/in/eugene-mashkin-88490883/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


Welcome to the seventh part of our Open Machine Learning Course!

In this lesson, we will work with unsupervised learning methods such as Principal Component Analysis (PCA) and clustering. You will learn why and how we can reduce the dimensionality of the original data and what the main approaches are for grouping similar data points.


## Article outline

```{contents}
```

## 1. Introduction

Unsupervised algorithms look for structure without using target labels. This lets us work with data that would be expensive to label, but makes evaluation harder: how do we tell whether the structure we find is useful?

One common task is dimensionality reduction. We might want to visualize a dataset in two dimensions, for example with t-SNE, or replace many correlated features with a smaller set of uncorrelated features before fitting a supervised model.

## 2. Principal Component Analysis (PCA)

### Intuition and mathematical formulation

Imagine a cloud of points shaped like an elongated ellipsoid. If you had to summarize each point by just one coordinate, which direction would you choose? Projecting onto the long axis would preserve the most variation.

<img src="https://habrastorage.org/getpro/habr/post_images/bb6/fe7/f06/bb6fe7f06e114bcc9c354a1cb025b966.png" width="400" alt="Principal axes of a cloud of points">

Principal component analysis (PCA) finds this direction, then looks for the direction of greatest remaining variance perpendicular to it, and so on. We can keep just the first few axes. The ellipsoid is a useful picture, not an assumption about the distribution of the data.

> "To deal with hyper-planes in a 14 dimensional space, visualize a 3D space and say 'fourteen' very loudly. Everyone does it." - Geoffrey Hinton


Suppose we want to reduce $d$ features to $k \leq d$ dimensions. For a random observation $x$ represented as a column vector with mean $\mu$, the covariance of features $i$ and $j$ is

$$\operatorname{Cov}(x_i, x_j) = E[(x_i - \mu_i)(x_j - \mu_j)] = E[x_i x_j] - \mu_i \mu_j.$$

The covariance matrix $\Sigma = E[(x-\mu)(x-\mu)^T]$ is symmetric. Its diagonal entries are the feature variances. To estimate it from $n>1$ observations arranged in the rows of a matrix $X$, subtract each column's mean to obtain $X_c$. The sample covariance matrix is

$$S = \frac{1}{n-1} X_c^T X_c.$$

Projecting onto a unit vector $w$ gives a column of scores $X_c w$ with sample variance $w^T S w$. By the [Rayleigh quotient](https://en.wikipedia.org/wiki/Rayleigh_quotient), the largest possible variance is the largest eigenvalue of $S$. A corresponding unit eigenvector gives the first principal axis. Recall that an eigenvector $w_i$ with eigenvalue $\lambda_i$ satisfies $S w_i = \lambda_i w_i$.

Choose orthonormal eigenvectors in order of decreasing eigenvalue and collect the first $k$ in the columns of $W_k$. Our new coordinates are $X_c W_k$. These scores are uncorrelated because their covariance matrix $W_k^T S W_k$ is diagonal. The fraction of total variance retained is $\sum_{i=1}^k \lambda_i / \sum_{i=1}^d \lambda_i$, provided the total variance is positive.

PCA is sensitive to feature scales. Scikit-learn's `PCA` centers each feature but does not standardize it. If features use different units, consider standardizing them first.

### Fisher's iris dataset

Let's start by plotting three of the four measurements in the iris dataset.

```{code-cell} ipython3
import numpy as np
from sklearn import datasets, decomposition

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white")

# Load the iris dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Plot the dataset in 3D ignoring Petal Width
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2],
           c=y, cmap='viridis', alpha=0.7)
ax.set_xlabel('Sepal Length')
ax.set_ylabel('Sepal Width')
ax.set_zlabel('Petal Length');
```

Can we use just two principal components instead of all four measurements to classify the flowers? First, let's measure the test accuracy of a shallow decision tree on the original features.

```{code-cell} ipython3
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

clf = DecisionTreeClassifier(max_depth=2, random_state=42)
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.5f}")
```

Fit PCA only on the training set, so the test measurements cannot influence the axes. We can still project all the flowers onto those axes for visualization.

```{code-cell} ipython3
pca = decomposition.PCA(n_components=2).fit(X_train)
X_pca = pca.transform(X)

# Plotting the results of PCA
plt.plot(X_pca[y == 0, 0], X_pca[y == 0, 1], "bo", label="Setosa")
plt.plot(X_pca[y == 1, 0], X_pca[y == 1, 1], "go", label="Versicolour")
plt.plot(X_pca[y == 2, 0], X_pca[y == 2, 1], "ro", label="Virginica")
plt.legend(loc=0);
```


```{code-cell} ipython3
clf.fit(pca.transform(X_train), y_train)
print(f"Accuracy: {clf.score(pca.transform(X_test), y_test):.5f}")
```

On this split the tree classifies 41 of 45 test flowers correctly after PCA, compared with 40 before. PCA maximizes variance, not class separation. Reducing the number of features can help a classifier, but it can also discard useful information. Compare the two test scores above with the fractions of training variance retained below. Each coefficient multiplies a **centered** feature.

```{code-cell} ipython3
for i, component in enumerate(pca.components_):
    print(f"PC{i + 1}: {pca.explained_variance_ratio_[i]:.2%} of training variance")
    print(" ".join(
        f"{value:+.3f} × {name}" for value, name in zip(component, iris.feature_names)
    ))
```

### Handwritten digits

Let's revisit the dataset from [Topic 3](topic03). Scikit-learn's `load_digits` contains $8 \times 8$ grayscale images, not the $28 \times 28$ images in MNIST. Each row of `X` holds 64 pixel intensities.

```{code-cell} ipython3
digits = datasets.load_digits()
X = digits.data
y = digits.target
```

Reshape the first ten rows to see the images.

```{code-cell} ipython3
plt.figure(figsize=(16, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X[i, :].reshape([8, 8]), cmap="gray");
```

How well can we distinguish the digits after projecting onto just two axes? We use the labels only to color the points.

```{code-cell} ipython3
pca = decomposition.PCA(n_components=2)
X_reduced = pca.fit_transform(X)

print(f"Projecting {X.shape[1]}-dimensional data to 2D")

plt.figure(figsize=(12, 10))
plt.scatter(
    X_reduced[:, 0],
    X_reduced[:, 1],
    c=y,
    edgecolor="none",
    alpha=0.7,
    s=40,
    cmap=plt.get_cmap("nipy_spectral", 10),
    vmin=-0.5, vmax=9.5,
)
plt.colorbar(ticks=range(10), label="Digit")
plt.title("Handwritten digits: PCA projection");
```

Some digits form distinct groups, but others overlap. Let's compare this linear projection with t-SNE, a nonlinear method that tries to preserve local neighborhoods. It often takes longer but reveals more detail here. Be careful: distances between groups in a t-SNE plot need not reflect distances in the original space.

```{code-cell} ipython3
%%time

from sklearn.manifold import TSNE

tsne = TSNE(random_state=17)

X_tsne = tsne.fit_transform(X)

plt.figure(figsize=(12, 10))
plt.scatter(
    X_tsne[:, 0],
    X_tsne[:, 1],
    c=y,
    edgecolor="none",
    alpha=0.7,
    s=40,
    cmap=plt.get_cmap("nipy_spectral", 10),
    vmin=-0.5, vmax=9.5,
)
plt.colorbar(ticks=range(10), label="Digit")
plt.title("Handwritten digits: t-SNE embedding");
```

Two dimensions are convenient for plotting, but what if our aim is to explain at least 90% of the variance? Let's add up the entries of `explained_variance_ratio_` and find the first component count that reaches this threshold. Counts start at one, whereas array indices start at zero.

```{code-cell} ipython3
pca = decomposition.PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
n_components = np.searchsorted(cumulative, 0.9) + 1
print(f"{n_components} components explain {cumulative[n_components - 1]:.2%} of the variance.")

plt.figure(figsize=(10, 7))
plt.plot(np.arange(1, len(cumulative) + 1), cumulative, color="k", lw=2)
plt.xlabel("Number of components")
plt.ylabel("Cumulative fraction of variance explained")
plt.yticks(np.arange(0, 1.1, 0.1))
plt.axvline(n_components, c="b")
plt.axhline(0.9, c="r")
plt.show()
```

Here, 20 components explain 89.43% of the variance, while 21 explain 90.32%.

## 3. Clustering

Clustering groups observations according to a notion of similarity. The result depends on how we define similarity and what cluster shapes the algorithm favors. Some algorithms, such as K-means, also give us a simple rule for assigning new points to existing clusters.

<figure><img src="https://habrastorage.org/getpro/habr/post_images/8b9/ae5/586/8b9ae55861f22a2809e8b3a00ef815ad.png" alt="Different clustering algorithms applied to the same synthetic datasets"><figcaption>Examples of clustering results from scikit-learn.</figcaption></figure>

### K-means

Here's how the standard K-means algorithm works:

1. Choose a number of clusters $k$.
2. Initialize $k$ centroids, for example by sampling observations.
3. Assign each observation to its nearest centroid in Euclidean distance.
4. Replace each centroid with the mean of the observations assigned to it. If a cluster is empty, its center needs special handling, such as reinitialization.
5. Repeat steps 3 and 4 until the centroids stabilize or a limit on the number of iterations is reached.

This algorithm is easy to describe and visualize. Let's take a look.


```{code-cell} ipython3
# Generate 50 points from each of three distributions.
X = np.zeros((150, 2))

np.random.seed(seed=42)
X[:50, 0] = np.random.normal(loc=0.0, scale=0.3, size=50)
X[:50, 1] = np.random.normal(loc=0.0, scale=0.3, size=50)

X[50:100, 0] = np.random.normal(loc=2.0, scale=0.5, size=50)
X[50:100, 1] = np.random.normal(loc=-1.0, scale=0.2, size=50)

X[100:150, 0] = np.random.normal(loc=-1.0, scale=0.2, size=50)
X[100:150, 1] = np.random.normal(loc=2.0, scale=0.5, size=50)

plt.figure(figsize=(5, 5))
plt.plot(X[:, 0], X[:, 1], "bo");
```


```{code-cell} ipython3
# Compute distances between all pairs of rows from two arrays.
from scipy.spatial.distance import cdist

# Initialize three centroids at random.
np.random.seed(seed=42)
centroids = np.random.normal(loc=0.0, scale=1.0, size=6)
centroids = centroids.reshape((3, 2))

cent_history = []
cent_history.append(centroids)

for i in range(3):
    # Calculating the distance from a point to a centroid
    distances = cdist(X, centroids)
    # Find the nearest centroid for each point.
    labels = distances.argmin(axis=1)

    # Update each centroid using the points assigned to it.
    centroids = centroids.copy()
    centroids[0, :] = np.mean(X[labels == 0, :], axis=0)
    centroids[1, :] = np.mean(X[labels == 1, :], axis=0)
    centroids[2, :] = np.mean(X[labels == 2, :], axis=0)

    cent_history.append(centroids)
```


```{code-cell} ipython3
# Let's plot K-means
plt.figure(figsize=(8, 8))
for i in range(4):
    distances = cdist(X, cent_history[i])
    labels = distances.argmin(axis=1)

    plt.subplot(2, 2, i + 1)
    plt.plot(X[labels == 0, 0], X[labels == 0, 1], "bo", label="cluster #1")
    plt.plot(X[labels == 1, 0], X[labels == 1, 1], "co", label="cluster #2")
    plt.plot(X[labels == 2, 0], X[labels == 2, 1], "mo", label="cluster #3")
    plt.plot(cent_history[i][:, 0], cent_history[i][:, 1], "rX")
    plt.legend(loc=0)
    plt.title(f"After {i} updates" if i else "Initial assignment")
```

Why use Euclidean distance and the mean together? For a fixed cluster, its mean minimizes the sum of **squared Euclidean distances** to the center. Assigning each point to its nearest center and recomputing the means cannot increase that sum. Switching to an arbitrary distance while keeping the mean update breaks this argument.

The result depends on the initial centers. Instead of averaging centroids across runs (cluster numbers need not correspond), run K-means from several initializations and keep the solution with the lowest objective.

(topic07_elbow)=
### Choosing the number of clusters for K-means

For a partition $C = \{C_1, \ldots, C_k\}$ with centroids $\mu_j$, the objective, called *inertia* in scikit-learn, is

$$J(C) = \sum_{j=1}^k \sum_{i \in C_j} \lVert x_i - \mu_j \rVert_2^2.$$

The best possible inertia cannot increase as we add clusters. In fact, we can reach zero by giving each observation its own cluster. So minimizing inertia alone won't help us choose $k$.

Instead, plot the fitted inertia $J_k$ against $k$ and look for an **elbow**: a point after which the improvement slows sharply. One heuristic compares the next drop in inertia with the previous one:

$$D(k) = \frac{|J_k - J_{k+1}|}{|J_{k-1} - J_k|}.$$

Consider interior values of $k$ with nonzero denominators and look for a small ratio. The minimum is a candidate, not proof of an optimal cluster count. Some datasets have no clear elbow.

```{code-cell} ipython3
from sklearn.cluster import KMeans
```

```{code-cell} ipython3
inertia = []
for k in range(1, 8):
    kmeans = KMeans(n_clusters=k, random_state=1, n_init=10).fit(X)
    inertia.append(kmeans.inertia_)
```

```{code-cell} ipython3
plt.plot(range(1, 8), inertia, marker="s")
plt.xlabel("$k$")
plt.ylabel("Inertia $J_k$");
```

The curve flattens noticeably after $k=3$, consistent with the three groups we generated.

### Computational issues

Finding the global minimum of the K-means objective is NP-hard in general. The iterative algorithm above is a heuristic: each iteration takes roughly $O(nkd)$ operations to assign $n$ observations with $d$ features to $k$ centers. In scikit-learn's [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html), `n_init` controls the number of starts. More starts cost time but can reduce sensitivity to initialization.

For large datasets, [MiniBatch K-means](https://scikit-learn.org/stable/auto_examples/cluster/plot_mini_batch_kmeans.html) updates running averages of the centers using small batches rather than visiting every point at each iteration.

### Affinity propagation

Unlike K-means, affinity propagation chooses representatives (*exemplars*) from the observations themselves and doesn't require a fixed cluster count. For $i\ne k$, a common similarity is $s(i,k)=-\lVert x_i-x_k\rVert_2^2$: closer observations have larger similarities. The diagonal $s(k,k)$ represents the *preference* for choosing $k$ as an exemplar. Higher preferences tend to produce more clusters.

Two matrices of messages start at zero. The **responsibility** $r(i,k)$ measures how strongly observation $i$ favors candidate $k$ over its best alternative. The **availability** $a(i,k)$ reflects the support from other observations for choosing $k$ as an exemplar. The undamped updates are

$$r(i,k) \leftarrow s(i,k) - \max_{k' \ne k} \{a(i,k') + s(i,k')\},$$

$$a(i,k) \leftarrow \min\left(0, r(k,k) + \sum_{i' \notin \{i,k\}} \max(0,r(i',k))\right), \quad i \ne k,$$

$$a(k,k) \leftarrow \sum_{i' \ne k} \max(0,r(i',k)).$$

In practice, each update is blended with the previous message to reduce oscillations. A positive value of $a(k,k)+r(k,k)$ identifies a candidate exemplar. Points can then be assigned to their most similar exemplar.

### Spectral clustering

Think of observations as vertices of an undirected graph. Unlike the negative similarities above, standard spectral clustering uses **nonnegative** edge weights. One choice is $A_{ij}=\exp(-\gamma\lVert x_i-x_j\rVert_2^2)$ for $i\ne j$ and $\gamma>0$, with $A_{ii}=0$. Nearby points are connected more strongly. Another choice is a symmetric nearest-neighbor graph.

We want strong connections within groups and weak connections between groups. The [normalized cut](https://people.eecs.berkeley.edu/~malik/papers/SM-ncut.pdf) criterion weighs the edges crossing a split relative to each group's total connection weight. A spectral relaxation uses eigenvectors associated with the smallest eigenvalues of a normalized graph Laplacian. With degree matrix $D_{ii}=\sum_j A_{ij}$ and no isolated vertices, the symmetric normalized Laplacian is $I-D^{-1/2} A D^{-1/2}$. We can cluster the rows of the resulting eigenvector matrix using K-means. This can reveal groups that aren't compact in the original coordinates.

### Agglomerative clustering

Agglomerative clustering builds a hierarchy from the bottom up:

1. Start with one cluster per observation.
2. Find the pair of clusters with the smallest linkage value.
3. Merge them and update the linkages to the new cluster.
4. Repeat until one cluster remains, or stop at a chosen cluster count or threshold.

What makes two clusters close? For clusters $C_i$ and $C_j$ of sizes $n_i$ and $n_j$, common linkage rules include:

- **Single:** the closest pair, $\min_{x\in C_i,\,y\in C_j}\lVert x-y\rVert_2$.
- **Complete:** the farthest pair, $\max_{x\in C_i,\,y\in C_j}\lVert x-y\rVert_2$.
- **Average:** the mean pairwise distance, $\frac{1}{n_i n_j}\sum_{x\in C_i}\sum_{y\in C_j}\lVert x-y\rVert_2$.
- **Centroid:** the distance between means, $\lVert\mu_i-\mu_j\rVert_2$.
- **Ward:** choose the merge with the smallest increase in within-cluster sum of squares, $\frac{n_i n_j}{n_i+n_j}\lVert\mu_i-\mu_j\rVert_2^2$.

A dendrogram shows the sequence and heights of the merges. Let's apply single linkage to the same synthetic **points** as before, not to the K-means centroids. A horizontal cut gives a partition; the color threshold below illustrates one choice.

```{code-cell} ipython3
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist

# pdist returns the pairwise distances in condensed form.
distance_mat = pdist(X)
Z = hierarchy.linkage(distance_mat, "single")
plt.figure(figsize=(10, 5))
hierarchy.dendrogram(Z, color_threshold=0.5)
plt.ylabel("Single-linkage distance");
```

### Evaluating clusters

**External metrics** compare a clustering with a reference partition, such as known class labels. **Internal metrics** assess it using only the observations, a distance measure and the cluster assignments. The two approaches can disagree: the most compact groups need not match the classes we care about. All the following metrics are available in `sklearn.metrics`.

**Adjusted Rand index (ARI)**

Consider all unordered pairs among $n$ observations. Let $a$ count pairs grouped together in both partitions, and $b$ count pairs separated in both. For $n\geq 2$, the Rand index is the fraction of pairs on which the partitions agree:

$$\mathrm{RI} = \frac{2(a+b)}{n(n-1)}.$$

Many pairs can agree by chance, especially when both partitions contain many small clusters. The adjusted Rand index subtracts the expected agreement under random permutations preserving the cluster sizes:

$$\mathrm{ARI} = \frac{\mathrm{RI} - E[\mathrm{RI}]}{1 - E[\mathrm{RI}]}.$$

ARI is symmetric and invariant to renumbering clusters. Identical partitions score 1 (also by convention for identical degenerate partitions). A score near zero indicates agreement at about the chance level. Negative values mean *less* agreement than expected by chance, not independence.

**Adjusted mutual information (AMI)**

Pick an observation uniformly at random. Its class $C$ and cluster $K$ are discrete random variables. [Mutual information](https://en.wikipedia.org/wiki/Mutual_information) measures how much knowing one reduces uncertainty about the other: $I(C;K)=H(C)-H(C\mid K)$, where $H$ denotes entropy.

Unadjusted mutual information tends to increase as the number of clusters grows, even for random partitions. AMI subtracts the expected mutual information under the same permutation model and normalizes the result. Like ARI, it is symmetric, is unaffected by label permutations, reaches 1 for a perfect match, and can be negative when agreement is below chance.

**Homogeneity, completeness and V-measure**

Homogeneity asks whether each cluster contains only one class. Completeness asks whether all members of each class end up together. Their definitions are

$$h = 1 - \frac{H(C\mid K)}{H(C)}, \qquad c = 1 - \frac{H(K\mid C)}{H(K)}.$$

If either denominator is zero, the corresponding score is defined as 1. Both scores range from 0 to 1. Exchanging the class and cluster labels swaps the scores. For example, putting every observation in its own cluster guarantees perfect homogeneity but splits any class with multiple members. Putting everything in one cluster guarantees perfect completeness.

The default V-measure combines both scores with a symmetric harmonic mean:

$$V = \frac{2hc}{h+c}.$$

If both scores are zero, $V=0$. None of these three metrics adjusts for chance. This matters especially with small samples or many clusters.

**Silhouette**

Silhouette is an internal metric. For each observation, let $a$ be its mean distance to the other observations in its cluster. For each other cluster, compute its mean distance to the observations in that cluster; let $b$ be the smallest such mean. The observation's silhouette coefficient is

$$s = \frac{b-a}{\max(a,b)}.$$

Scikit-learn assigns zero to singletons and to observations with $a=b=0$. The overall score averages the coefficients and requires between 2 and $n-1$ clusters. Values near 1 indicate well-separated points, values near zero indicate overlap, and negative values mean another cluster is closer on average. Comparing scores across $k$ can help choose a partition, but the criterion favors compact, separated clusters.

Let's compare the metrics on all 64 features of the handwritten digits. Three algorithms are given the number of classes, while affinity propagation chooses its own number of clusters. Keep that difference in mind when comparing their scores.

```{code-cell} ipython3
import pandas as pd
from sklearn import metrics
from sklearn.cluster import AffinityPropagation, AgglomerativeClustering, SpectralClustering

X, y = digits.data, digits.target
algorithms = {
    "K-means": KMeans(n_clusters=10, random_state=1, n_init=10),
    "Affinity": AffinityPropagation(random_state=1),
    "Spectral": SpectralClustering(n_clusters=10, random_state=1, affinity="nearest_neighbors"),
    "Agglomerative": AgglomerativeClustering(n_clusters=10),
}

results = {}
for name, algo in algorithms.items():
    labels = algo.fit_predict(X)
    results[name] = {
        "Clusters": np.unique(labels).size,
        "ARI": metrics.adjusted_rand_score(y, labels),
        "AMI": metrics.adjusted_mutual_info_score(y, labels),
        "Homogeneity": metrics.homogeneity_score(y, labels),
        "Completeness": metrics.completeness_score(y, labels),
        "V-measure": metrics.v_measure_score(y, labels),
        "Silhouette": metrics.silhouette_score(X, labels),
    }

pd.DataFrame.from_dict(results, orient="index")
```

## 4. Useful links

- [Overview of clustering methods in scikit-learn](https://scikit-learn.org/stable/modules/clustering.html)
- [PCA in scikit-learn](https://scikit-learn.org/stable/modules/decomposition.html#pca)
- [Notebook on K-means and the expectation–maximization algorithm](https://github.com/diefimov/MTH594_MachineLearning/blob/master/ipython/Lecture10.ipynb)
