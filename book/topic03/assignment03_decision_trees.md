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

(assignment03)=

# Assignment #3 (demo). Decision trees with a toy task and the UCI Adult dataset

```{figure} /_static/img/ods_stickers.jpg
:alt: Open Data Science community stickers
```

<p style="text-align: center;"><strong><a href="https://mlcourse.ai">mlcourse.ai</a> – Open Machine Learning Course</strong></p>

Authors: [Maria Kuna (Sumarokova)](https://www.linkedin.com/in/mariia-kuna-230b4054/) and [Yury Kashnitsky](https://www.linkedin.com/in/kashnitskiy/). Translated and edited by Gleb Filatov, Aleksey Kiselev, [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

You can also find the [assignment](https://www.kaggle.com/code/kashnitsky/a3-demo-decision-trees) and [solution](https://www.kaggle.com/code/kashnitsky/a3-demo-decision-trees-solution) on Kaggle. Submit your answers to the seven questions using the [answer form](https://docs.google.com/forms/d/1wfWYYoqXTkZNOPy1wpewACXaj2MZjBdLOL58htGWYBA/viewform).

This page is read-only. Open an editable copy in Jupyter and fill in the cells marked `# Your code here`. Then compare your work with the {ref}`solution <assignment03_solution>`.

```{code-cell} ipython3
from collections import Counter
from math import log2
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
```

## Part 1. Toy dataset "Will They? Won't They?"

A decision tree makes predictions by asking a sequence of questions. Let's work through a small binary classification problem before we use the same idea in a random forest.

In this fictional example, we want to predict whether someone will go on a second date. We have four categorical features from the first date and a binary target, `Will_go`: 1 means yes and 0 means no.

### Training data

Use `pd.get_dummies` to turn each category into a binary feature. For example, `Looks_handsome` is 1 when `Looks` is `handsome` and 0 otherwise.

```{code-cell} ipython3
features = ["Looks", "Alcoholic_beverage", "Eloquence", "Money_spent"]

df_train = {}
df_train["Looks"] = [
    "handsome",
    "handsome",
    "handsome",
    "repulsive",
    "repulsive",
    "repulsive",
    "handsome",
]
df_train["Alcoholic_beverage"] = ["yes", "yes", "no", "no", "yes", "yes", "yes"]
df_train["Eloquence"] = ["high", "low", "average", "average", "low", "high", "average"]
df_train["Money_spent"] = ["lots", "little", "lots", "little", "lots", "lots", "lots"]
df_train["Will_go"] = [1, 0, 1, 0, 0, 1, 1]

train_dates = pd.get_dummies(pd.DataFrame(df_train), columns=features, dtype=int)
train_dates
```

### Test data

We don't know the outcomes for these three dates. Keep the target out of the feature matrix when fitting the tree.

```{code-cell} ipython3
df_test = {}
df_test["Looks"] = ["handsome", "handsome", "repulsive"]
df_test["Alcoholic_beverage"] = ["no", "yes", "yes"]
df_test["Eloquence"] = ["average", "high", "average"]
df_test["Money_spent"] = ["lots", "little", "lots"]
df_test = pd.get_dummies(pd.DataFrame(df_test), columns=features, dtype=int)
y = train_dates["Will_go"]
df_train = train_dates.drop(columns="Will_go")
df_test = df_test.reindex(columns=df_train.columns, fill_value=0)
df_test
```

None of the test examples has low eloquence. Reindexing keeps `Eloquence_low` in the training data and gives it a column of zeros in the test data. The columns now match in both name and order.

### Draw a decision tree by hand

Start with the following calculations. Use base-2 logarithms and report entropy and information gain in bits.

1\. What is the entropy $S_0$ of `Will_go` in the training data?

```{code-cell} ipython3
# Your code here
```

2\. Split the training data on `Looks_handsome`. What are the entropies $S_1$ for `Looks_handsome = 1` and $S_2$ for `Looks_handsome = 0`? What is the information gain of this split?

```{code-cell} ipython3
# Your code here
```

Sketch a tree that classifies all seven training examples correctly. You don't have to start with `Looks_handsome`.

### Train and plot a decision tree

Fit a `DecisionTreeClassifier` with `criterion="entropy"` and `random_state=17`. Use `plot_tree` to display the tree and predict the three test outcomes.

```{code-cell} ipython3
# Your code here
```

## Part 2. Functions for calculating entropy and information gain

Here are 9 blue balls and 11 yellow balls, labeled 1 and 0 respectively. Their positions run from 0 to 19.

```{figure} /_static/img/decision_tree3.png
:alt: Twenty balls in a row, with 9 blue and 11 yellow.
```

Split the balls at $x \leq 12$. Position 12 belongs to the left group.

```{figure} /_static/img/decision_tree4.png
:alt: The left group has 8 blue and 5 yellow balls. The right group has 1 blue and 6 yellow balls.
```

```{code-cell} ipython3
balls = [0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1]
balls_left = balls[:13]
balls_right = balls[13:]
```

### Shannon entropy

Implement `entropy` for any number of classes. You can use `Counter` to count the labels. Return 0 for a pure group and, by convention, for an empty group.

```{code-cell} ipython3
def entropy(a_list):
    # Your code here
    pass
```

Check the function on the three groups and on a fair six-sided die.

```{code-cell} ipython3
# Uncomment these checks after implementing entropy.
# print(entropy(balls))
# print(entropy(balls_left))
# print(entropy(balls_right))
# print(entropy([1, 2, 3, 4, 5, 6]))
```

3\. What is the entropy of `balls_left`?

4\. What is the entropy of a fair six-sided die?

### Information gain

Implement `information_gain`. Subtract the weighted average of the two child entropies from the parent entropy.

```{code-cell} ipython3
def information_gain(root, left, right):
    """Compute the gain for a nonempty group split into left and right."""
    # Your code here
    pass


# print(information_gain(balls, balls_left, balls_right))
```

5\. What is the information gain from splitting `balls` into `balls_left` and `balls_right`?

Now return to the dates. Compute the information gain for each binary feature and compare the result for `Looks_handsome` with your answer to Question 2.

```{code-cell} ipython3
def information_gains(X, y):
    """Return the gain for each binary column of X, indexed by column name."""
    # Your code here
    pass


# information_gains(df_train, y)
```

### Optional: build a tree recursively

Use `information_gains` to choose a split at each node and draw the resulting tree as indented text. Stop at a pure node or when no feature varies within the node. In the latter case, predict a majority class.

```{code-cell} ipython3
# Your code here
```

## Part 3. The UCI Adult dataset

Use the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) to predict whether someone's annual income exceeds \$50,000. The two classes are `<=50K` (0) and `>50K` (1).

- **Numerical features:** `Age`, `fnlwgt` (a census sampling weight), `Education_Num` (an ordered code for education level), `Capital_Gain`, `Capital_Loss` and `Hours_per_week`.
- **Categorical features:** `Workclass`, `Education`, `Marital_Status`, `Occupation`, `Relationship`, `Race`, `Sex` and `Country`.

### Read the training and test data

Use the course repository's CSV files if you're running this notebook from the topic directory. Otherwise, load the same files from GitHub. The test file contains a comment starting with `|`. Skip it so pandas reads `Age` as a number. Both files use the misspelled header `Martial_Status`, which we'll correct when reading them.

```{code-cell} ipython3
DATA_PATH = "../../../data/"
files = ("adult_train.csv", "adult_test.csv")
if not all(Path(DATA_PATH, name).is_file() for name in files):
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"


def read_adult(path):
    data = pd.read_csv(path, sep=";", comment="|", skipinitialspace=True, na_values="?")
    return data.rename(columns={"Martial_Status": "Marital_Status"})


data_train = read_adult(DATA_PATH + "adult_train.csv")
data_test = read_adult(DATA_PATH + "adult_test.csv")
print(data_train.shape, data_test.shape)
data_train.head()
```

We have 32,561 training examples and 16,281 test examples. The test labels have an extra period at the end. Remove it and map both sets of labels to integers before separating the features and targets.

```{code-cell} ipython3
labels = {"<=50K": 0, ">50K": 1}
y_train = data_train["Target"].map(labels).astype(int)
y_test = data_test["Target"].str.removesuffix(".").map(labels).astype(int)
X_train = data_train.drop(columns="Target")
X_test = data_test.drop(columns="Target")
print(y_train.value_counts())
print(f"Training accuracy from always predicting 0: {y_train.eq(0).mean():.1%}")
```

Always predicting `<=50K` is already about 76% accurate on the training data, but misses everyone in the higher-income class. We'll use accuracy for this exercise; for a fuller assessment, also check precision and recall for `>50K`.

### Explore the features

Check the types and count missing values in both splits. In the course files, missing categories are stored as empty fields; `na_values="?"` also handles the placeholder used by UCI.

```{code-cell} ipython3
numerical_columns = X_train.select_dtypes(include="number").columns.tolist()
categorical_columns = X_train.select_dtypes(exclude="number").columns.tolist()

pd.DataFrame({
    "train type": X_train.dtypes,
    "test type": X_test.dtypes,
    "train missing": X_train.isna().sum(),
    "test missing": X_test.isna().sum(),
})
```

Only `Workclass`, `Occupation` and `Country` have missing values. Some numeric columns use floats in the test file and integers in the training file. Both are numeric, so we don't need to cast them.

Plot the training distributions. For readability, show only the ten most common categories per categorical feature.

```{code-cell} ipython3
fig, axes = plt.subplots(5, 3, figsize=(14, 15), layout="constrained")
for ax, name in zip(axes.flat, X_train.columns):
    column = X_train[name]
    if name in categorical_columns:
        column.value_counts().head(10).sort_values().plot.barh(ax=ax)
    else:
        column.hist(ax=ax)
    ax.set(title=name, ylabel="")
    ax.locator_params(axis="x", nbins=3)
for ax in axes.flat[X_train.shape[1]:]:
    ax.remove()
```

Most records have zero capital gains and losses. For categorical features, even the list of possible values can differ between the two splits:

```{code-cell} ipython3
set(X_train["Country"].dropna()) - set(X_test["Country"].dropna())
```

`Holand-Netherlands` (the dataset's spelling) occurs only in training. If we encoded each split separately, one column would be missing from the test data.

### Preprocess features within each fold

Keep rows with missing values by filling categorical gaps with the most frequent category and numerical gaps, if any, with the median. One-hot encode the categorical features. `OneHotEncoder` retains the training columns even for categories absent from the test set. With `handle_unknown="ignore"`, an unseen category produces all zeros for that feature.

Put these steps and the classifier in a `Pipeline`. Cross-validation then learns the fill values and categories from each fold's training rows only. When we fit on all training rows, we use that same fitted preprocessing to transform the test rows.

```{code-cell} ipython3
def with_preprocessing(classifier):
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical_columns),
        ("cat", categorical, categorical_columns),
    ])
    return Pipeline([("preprocess", preprocess), ("model", classifier)])
```

Pass the original `X_train` and `X_test` to the pipeline. Use cross-validation on the training set to choose hyperparameters, not the test results. The test comparisons below are for illustration.

### 3.1 Decision tree without parameter tuning

Fit a `DecisionTreeClassifier` with `max_depth=3` and `random_state=17` using `with_preprocessing`. Predict the test labels and compute accuracy with `accuracy_score`.

```{code-cell} ipython3
# Your code here
```

6\. What is the test accuracy of the depth-3 tree with `random_state=17`?

### 3.2 Decision tree with parameter tuning

Use `GridSearchCV` with five folds to compare maximum depths from 2 through 10. Keep `random_state=17`. Report the best depth and mean validation accuracy. The prefix `model__` tells the pipeline that `max_depth` belongs to the classifier step named `model`.

```{code-cell} ipython3
tree_params = {"model__max_depth": range(2, 11)}
# Your code here
```

For Question 7, evaluate a tree with `max_depth=9` and `random_state=17` on the test data even if your search selected a different depth.

```{code-cell} ipython3
# Your code here
```

7\. What is the test accuracy of the depth-9 tree with `random_state=17`?

### 3.3 (Optional) Random forest without parameter tuning

A random forest averages class probabilities from many decision trees. By default, each tree trains on a bootstrap sample of rows, and each split considers a random subset of features.

Use `with_preprocessing` and a `RandomForestClassifier` with 100 trees and `random_state=17`. Compute the mean accuracy with three-fold cross-validation using `cross_val_score`. Then fit on all training rows and evaluate test accuracy.

```{code-cell} ipython3
# Your code here
```

### 3.4 (Optional) Random forest with parameter tuning

Use `GridSearchCV` with three folds to tune a forest of **10 trees** with `random_state=17`. Search the grid below for `max_depth` and `max_features` (the number of features considered at each split, not per tree). Report the best parameters, mean validation accuracy and test accuracy. How does the result compare with the 100-tree forest?

```{code-cell} ipython3
forest_params = {
    "model__max_depth": range(10, 16),
    "model__max_features": range(5, 105, 20),
}
# Your code here
```
