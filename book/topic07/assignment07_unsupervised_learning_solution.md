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

(assignment07_solution)=

# Assignment #7 (demo). Unsupervised learning. Solution

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Authors: [Olga Daykhovskaya](https://www.linkedin.com/in/odaykhovskaya/), [Yury Kashnitsky](https://yorko.github.io). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

**On Kaggle:** [Assignment](https://www.kaggle.com/code/kashnitsky/a7-demo-unsupervised-learning) and [solution](https://www.kaggle.com/code/kashnitsky/a7-demo-unsupervised-learning-solution).

Can we recognize what someone is doing from their phone's motion sensors? We'll try dimensionality reduction and clustering first, then use the activity labels to train a classifier.

In the [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), 30 volunteers wore a Samsung Galaxy S II at the waist while performing six activities. Each observation describes a 2.56-second window of accelerometer and gyroscope measurements. We're clustering **time windows**, not people.

Compare your answers with the results below. You can submit your answers in the [web form](https://docs.google.com/forms/d/1wBf5UoRndv6PpzIwYnM9f0ysoGa4Yqcqle-HBlBP5QQ/viewform).

```{code-cell} ipython3
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from matplotlib import pyplot as plt
from sklearn import metrics
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams["figure.figsize"] = (12, 9)
plt.rcParams["font.family"] = "DejaVu Sans"

RANDOM_STATE = 17
```

Use the local data if available. Otherwise, download the archive from UCI and read the four required files directly from it.

```{code-cell} ipython3
FILE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
DATA_PATH = Path("../../../data/large_files")
```

```{code-cell} ipython3
def load_har_dataset(data_path):
    folder = data_path / "UCI HAR Dataset"
    files = ["train/X_train.txt", "train/y_train.txt", "test/X_test.txt", "test/y_test.txt"]
    if all((folder / name).is_file() for name in files):
        return [np.loadtxt(folder / name) for name in files]

    archive = folder.with_suffix(".zip")
    if not archive.is_file():
        response = requests.get(FILE_URL, timeout=60)
        response.raise_for_status()
        archive = BytesIO(response.content)

    arrays = []
    with ZipFile(archive) as dataset:
        for name in files:
            with dataset.open(f"{folder.name}/{name}") as source:
                arrays.append(np.loadtxt(source))
    return arrays
```

```{code-cell} ipython3
X_train, y_train, X_test, y_test = load_har_dataset(DATA_PATH)
y_train = y_train.astype(int)
y_test = y_test.astype(int)
```

```{code-cell} ipython3
assert X_train.shape == (7352, 561) and y_train.shape == (7352,)
assert X_test.shape == (2947, 561) and y_test.shape == (2947,)
```

## Exploring the data with PCA

For this exploratory analysis only, combine `X_train` and `X_test` into `X` and concatenate `y_train` and `y_test` into `y` in the same order. We'll use the labels to interpret and evaluate the clusters, not to fit PCA or assign clusters. For classification we'll start again from the original split.

```{code-cell} ipython3
X = np.vstack([X_train, X_test])
y = np.hstack([y_train, y_test])
```

Find the distinct activity labels and count them.

```{code-cell} ipython3
np.unique(y)
```

```{code-cell} ipython3
n_classes = np.unique(y).size
```

The dataset uses the following activity codes:

- 1 – walking
- 2 – walking upstairs
- 3 – walking downstairs
- 4 – sitting
- 5 – standing
- 6 – lying down (called `LAYING` in the dataset)

Standardize `X` with `StandardScaler` using its default settings. Store the result in `X_scaled`.

```{code-cell} ipython3
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Apply `PCA` to `X_scaled`, retaining enough components to explain at least 90% of the variance. Set `random_state=RANDOM_STATE` and call the transformed data `X_pca`.

```{code-cell} ipython3
pca = PCA(n_components=0.9, random_state=RANDOM_STATE).fit(X_scaled)
X_pca = pca.transform(X_scaled)
```

**Question 1:** What is the minimum number of principal components needed to explain at least 90% of the variance in the standardized data?

```{code-cell} ipython3
X_pca.shape
```

**Answer options:**

- 56
- 65 **[+]**
- 66
- 193

**Question 2:** What percentage of the variance does the first principal component explain? Round to the nearest whole percent.

**Answer options:**

- 45
- 51 **[+]**
- 56
- 61

```{code-cell} ipython3
print(f"{pca.explained_variance_ratio_[0]:.0%}")
```

Plot the first two principal components, coloring each point by its activity label.

```{code-cell} ipython3
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, s=20, cmap="viridis")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(ticks=np.unique(y), label="Activity code");
```

**Question 3:** Which broad groups of activities can you distinguish in the two-dimensional plot?

**Answer options:**

- 1 cluster: all 6 activities
- 2 clusters: (walking, walking upstairs, walking downstairs) and (sitting, standing, lying down) **[+]**
- 3 clusters: (walking), (walking upstairs, walking downstairs) and (sitting, standing, lying down)
- 6 clusters

The first component almost separates the three walking activities from the three stationary activities. This does not mean that the individual activities within each group are easy to distinguish.

## Clustering activity windows

Fit `KMeans` on **all retained components** in `X_pca`. Use `n_clusters=n_classes`, `n_init=100` and `random_state=RANDOM_STATE`, leaving other parameters at their defaults. Store the assignments in `cluster_labels`. Here we know the number of activities, but in general we won't know how many clusters to look for.

```{code-cell} ipython3
kmeans = KMeans(n_clusters=n_classes, n_init=100, random_state=RANDOM_STATE)
kmeans.fit(X_pca)
cluster_labels = kmeans.labels_
```

Plot the first two principal components again, this time coloring points by their assigned cluster.

```{code-cell} ipython3
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, s=20, cmap="viridis")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(ticks=np.unique(cluster_labels), label="Cluster");
```

Compare the assigned clusters with the known activities. Cluster numbers are arbitrary: cluster 1 need not correspond to activity 1.

```{code-cell} ipython3
activities = ["walking", "walking upstairs", "walking downstairs", "sitting", "standing", "lying down"]
tab = pd.crosstab(y, cluster_labels, margins=True)
tab.index = activities + ["all"]
tab.columns = [f"cluster {i}" for i in range(n_classes)] + ["all"]
tab
```

For each activity, divide the largest count in its row (excluding the total) by the row total. This measures how concentrated the activity is in a single cluster, **not** how pure that cluster is. For example, if the 1,406 windows of walking downstairs were split across three clusters with counts of 900, 500 and 6, the fraction would be $900/1406 \approx 0.64$.

**Question 4:** Which activity has the highest fraction of its windows assigned to a single cluster?

**Answer options:**

- walking
- standing
- walking downstairs
- all three options are incorrect **[+]**

```{code-cell} ipython3
counts = tab.iloc[:-1, :-1]
concentration = counts.max(axis=1) / counts.sum(axis=1)
concentration.sort_values(ascending=False)
```

Walking upstairs has the highest concentration (about 80.38%), just ahead of lying down (80.14%). Neither appears among the first three choices.

Use the {ref}`elbow method <topic07_elbow>` to explore other cluster counts. Vary only `n_clusters` from 1 to 6. Plot the inertia (the sum of squared distances to the assigned centroids) against $k$, then compute the ratio of successive drops for $k=2,3,4,5$. With $J_k$ denoting the inertia for $k$ clusters, use

$$D(k) = \frac{|J_k - J_{k+1}|}{|J_{k-1} - J_k|}.$$

```{code-cell} ipython3
inertia = []
for k in range(1, n_classes + 1):
    model = KMeans(n_clusters=k, n_init=100, random_state=RANDOM_STATE)
    model.fit(X_pca)
    inertia.append(model.inertia_)
```

```{code-cell} ipython3
plt.plot(range(1, n_classes + 1), inertia, marker="s")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia");
```

```{code-cell} ipython3
drops = np.abs(np.diff(inertia))
ratios = pd.Series(drops[1:] / drops[:-1], index=range(2, n_classes), name="D(k)")
ratios
```

**Question 5:** Which number of clusters does the elbow method suggest here (smallest $D(k)$)?

**Answer options:**

- 1
- 2 **[+]**
- 3
- 4

Now fit an agglomerative clustering model with Ward linkage and six clusters on `X_pca`.

```{code-cell} ipython3
ag = AgglomerativeClustering(n_clusters=n_classes, linkage="ward").fit(X_pca)
```

Compare both six-cluster partitions with the true activity labels using the adjusted Rand index (ARI) from `sklearn.metrics`. Use the original `cluster_labels` from Question 4 for K-means.

```{code-cell} ipython3
print("K-means: ARI =", metrics.adjusted_rand_score(y, cluster_labels))
print("Agglomerative clustering: ARI =", metrics.adjusted_rand_score(y, ag.labels_))
```

**Question 6:** Select all the correct statements.

**Answer options:**

- On these data, K-means has a lower ARI than agglomerative clustering. **[+]**
- Renumbering clusters without changing their membership leaves ARI unchanged. **[+]**
- For random partitions with fixed cluster sizes, ARI is zero on average. **[+]**
- Identical partitions have an ARI of 0.

ARI compares pairs of observations, not the numeric cluster labels. The higher score here means better agreement with the activity labels. The adjustment subtracts the expected agreement under random permutations, so the chance baseline is zero. Identical partitions score **1**, not 0.

## Classification with a linear support vector machine

Return to the original train/test split. We'll use a [linear support vector classifier](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) to predict activities from all 561 features. Select `C` by mean accuracy in three-fold cross-validation (`GridSearchCV` with `cv=3`).

Use a `Pipeline` with a `StandardScaler` followed by the classifier (name the classifier step `svc`). Fit the search on **unscaled** `X_train` and `y_train`. This way the scaler learns the means and standard deviations from each training fold only. The search then refits the best pipeline on the whole training set. Use `%%time` at the top of each search cell to compare runtimes.

The original test set contains different volunteers from the training set. The three validation folds need not separate volunteers, though. If you wanted to estimate performance on new volunteers during cross-validation, you would group windows by volunteer.

```{code-cell} ipython3
svc = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
svc_params = {"svc__C": [0.001, 0.01, 0.1, 1, 10]}
```

```{code-cell} ipython3
model = Pipeline([("scale", StandardScaler()), ("svc", svc)])
```

```{code-cell} ipython3
%%time
best_svc = GridSearchCV(model, svc_params, cv=3)
best_svc.fit(X_train, y_train);
```

```{code-cell} ipython3
best_svc.best_params_, best_svc.best_score_
```

**Question 7:** Which value of `C` gives the highest mean cross-validation accuracy?

**Answer options:**

- 0.001
- 0.01
- 0.1 **[+]**
- 1
- 10

Predict the test labels with the fitted pipeline. In the confusion matrix, rows represent true activities and columns represent predictions. For each activity, divide its diagonal count by the column total for precision and by the row total for recall.

```{code-cell} ipython3
y_predicted = best_svc.predict(X_test)
```

```{code-cell} ipython3
tab = pd.crosstab(y_test, y_predicted, margins=True)
tab.index = activities + ["all"]
tab.columns = activities + ["all"]
tab
```

```{code-cell} ipython3
print(metrics.classification_report(y_test, y_predicted, target_names=activities, digits=4))
```

**Question 8:** Which activity has the lowest test precision? Which has the lowest test recall?

**Answer options:**

- precision – walking upstairs, recall – lying down
- precision – lying down, recall – sitting
- precision – walking, recall – walking
- precision – standing, recall – sitting **[+]**

Standing has the lowest precision (87.78%), and sitting has the lowest recall (86.76%). Many sitting windows are classified as standing, which hurts both scores.

Repeat the search with a `PCA` step between the scaler and the classifier. Use `n_components=0.9` and `random_state=RANDOM_STATE`. Fit the whole pipeline within each fold; do not reuse the PCA fitted during clustering. Keep the same `C` grid and folds. Compare the elapsed times and the best mean validation accuracies.

```{code-cell} ipython3
model_pca = Pipeline([
    ("scale", StandardScaler()),
    ("pca", PCA(n_components=0.9, random_state=RANDOM_STATE)),
    ("svc", svc),
])
```

```{code-cell} ipython3
%%time
best_svc_pca = GridSearchCV(model_pca, svc_params, cv=3)
best_svc_pca.fit(X_train, y_train);
```

```{code-cell} ipython3
best_svc_pca.best_params_, best_svc_pca.best_score_
```

**Question 9:** By how many percentage points does the best mean cross-validation accuracy drop when we add PCA? Round to the nearest whole percentage point.

**Answer options:**

- 0
- 2
- 4 **[+]**
- 10
- 20

```{code-cell} ipython3
drop = 100 * (best_svc.best_score_ - best_svc_pca.best_score_)
print(f"Accuracy drop: {drop:.2f} percentage points")
```

**Question 10:** Select all the correct statements.

**Answer options:**

- Adding PCA reduced mean cross-validation accuracy by more than 10 percentage points.
- PCA is often faster than t-SNE for visualization, but t-SNE can reveal nonlinear structure that PCA misses. **[+]**
- PCA forms linear combinations of the original features that can be hard to interpret. **[+]**

The first statement is false: the best mean accuracy falls from about 93.95% to 89.88%, a drop of 4.07 percentage points. The search with PCA is faster in this run, but timings depend on the machine. PCA prioritizes directions of high variance, not necessarily those most useful for predicting the activity. The nonlinear method t-SNE focuses on local neighborhoods, but it isn't always a better visualization. A principal component can mix many sensor measurements, making its physical meaning hard to explain.

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 7
:class: tip

Cracked the unsupervised learning demo? Extract **PCA eigenfaces** and cluster face images with pairwise similarities and dendrograms in [Bonus Assignment 7](bonus07) (full assignment + reference solution included in the Bonus Assignments pack).
```
