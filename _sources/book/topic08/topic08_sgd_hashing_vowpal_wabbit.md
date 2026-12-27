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

(topic08)=

# Topic 8. Vowpal Wabbit: Learning with Gigabytes of Data

```{figure} /_static/img/ods_stickers.jpg
:alt: Open Data Science community stickers
```

<p style="text-align: center;"><strong><a href="https://mlcourse.ai">mlcourse.ai</a> – Open Machine Learning Course</strong></p>

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Serge Oreshkov](https://www.linkedin.com/in/sergeoreshkov/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


This week, we'll explore two techniques that help Vowpal Wabbit train quickly: online learning and the hashing trick. We'll classify newsgroup posts and movie reviews here, then point you to a Kaggle Notebook on tagging Stack Overflow questions.

## Article outline

```{contents}
```

```{code-cell} ipython3
import os
import re
import subprocess

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.datasets import fetch_20newsgroups, load_files
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.utils import murmurhash3_32

%config InlineBackend.figure_formats = set(['retina'])
```

(stochastic-gradient-descent-and-online-learning)=
## 1. Stochastic gradient descent and online learning

(stochastic-gradient-descent)=
### 1.1. Stochastic gradient descent

Gradient descent is often one of the first optimization methods we learn. A variant, **stochastic gradient descent (SGD)**, is particularly useful for large datasets.

Recall that the gradient of a differentiable function $f$ is the vector of partial derivatives $\nabla f = (\partial f / \partial x_1, \ldots, \partial f / \partial x_n)^\top$. Where the gradient is nonzero, it points in the direction of steepest local increase under the Euclidean norm. Taking a sufficiently small step in the opposite direction decreases the function.

<div align="center">
<img src="../../_static/img/topic08/snowboarder_gesh.jpg" style="width: 70%;" alt="The author snowboarding in Sheregesh">
</div>

That's me snowboarding in Sheregesh, Russia. I highly recommend it if you like skiing or snowboarding! Imagine choosing the steepest downhill direction at each point on the slope. That's the idea behind following the negative gradient.

**Example**

Let's use simple linear regression to predict height from weight. We'll fit a straight line to the [SOCR height and weight data](https://github.com/Yorko/mlcourse.ai/blob/main/data/weights_heights.csv).

```{code-cell} ipython3
DATA_PATH = "../../../data/"
if not os.path.isfile(os.path.join(DATA_PATH, "weights_heights.csv")):
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
PATH_TO_WRITE_DATA = "../../../data/tmp"
os.makedirs(PATH_TO_WRITE_DATA, exist_ok=True)
data_demo = pd.read_csv(os.path.join(DATA_PATH, "weights_heights.csv"))
```


```{code-cell} ipython3
plt.scatter(data_demo["Weight"], data_demo["Height"])
plt.xlabel("Weight in lb")
plt.ylabel("Height in inches");
```



For each of the $\ell$ observations, let $x_i$ be the person's weight in pounds and $y_i$ their height in inches. We want the intercept $w_0$ and slope $w_1$ that minimize the squared errors of our predictions $\hat y_i = w_0 + w_1 x_i$:

$$
SE(w_0,w_1) = \frac{1}{2}\sum_{i=1}^{\ell}(y_i-w_0-w_1 x_i)^2 \longrightarrow \min_{w_0,w_1}.
$$

The factor $1/2$ simplifies the derivatives. The MSE is $2SE/\ell$, so it has the same minimizers, although scaling the loss also scales the gradient.

With learning rate $\eta > 0$, gradient descent updates each parameter using the partial derivative at the **current** weights:

$$
w_j^{(t+1)} = w_j^{(t)} - \eta\,\frac{\partial SE}{\partial w_j}(w_0^{(t)}, w_1^{(t)}), \qquad j \in \{0,1\}.
$$

Writing $r_i^{(t)} = y_i - w_0^{(t)} - w_1^{(t)}x_i$ for the residual, we get

$$
\begin{aligned}
w_0^{(t+1)} &= w_0^{(t)} + \eta \sum_{i=1}^{\ell}r_i^{(t)}, \\
w_1^{(t+1)} &= w_1^{(t)} + \eta \sum_{i=1}^{\ell}r_i^{(t)}x_i.
\end{aligned}
$$

The issue with **batch gradient descent** is that every update requires summing over the entire training set. What happens when we have billions of examples? For a broader discussion of optimization, see the [Numerical Computation chapter](https://www.deeplearningbook.org/contents/numerical.html) of *Deep Learning*.

<div align="center">
<img src="../../_static/img/topic08/overfitting_meme.jpeg" alt="A tired dog contemplating overfitting and exploding gradients">
</div>

Here's the motivation for SGD: choose one training example $i$ at random and use just its contribution to update the weights:

$$
\begin{aligned}
w_0^{(t+1)} &= w_0^{(t)} + \eta\,r_i^{(t)}, \\
w_1^{(t+1)} &= w_1^{(t)} + \eta\,r_i^{(t)}x_i.
\end{aligned}
$$

With uniform sampling, the expected gradient is that of the **average** half-squared loss $SE/\ell$, not the sum. We may need more updates, but each one is much cheaper. A compromise is to average gradients over a small *mini-batch* of examples.

Andrew Ng illustrates the difference in his [machine learning course](https://www.coursera.org/learn/machine-learning):

<div align="center">
<img src="../../_static/img/topic08/ng_contour_plots.png" alt="A smooth batch gradient descent path and a jagged SGD path on a contour plot">
</div>

Here $\theta_0$ and $\theta_1$ correspond to $w_0$ and $w_1$. The full gradient is perpendicular to the loss contour at each nonstationary point. Batch gradient descent follows the smoother red path. SGD follows the jagged magenta path and may temporarily move away from the minimum. With a suitable decreasing learning rate, SGD can converge to a minimum of this convex loss; a fixed learning rate can leave it fluctuating nearby.

(online-approach-to-learning)=
### 1.2. Online approach to learning

Instead of loading the whole training set into RAM, we can stream examples from disk and apply the update above as each one arrives. This is **online learning**: the model can learn incrementally, even when the data never fit in memory.

One full pass over the dataset is called an **epoch**. With stored data we can make several passes, but there is no guarantee that the loss will decrease after every epoch. With a live data stream we may see each example only once.

For more on convex optimization, I recommend [*Convex Optimization* by Stephen Boyd and Lieven Vandenberghe](https://www.amazon.com/Convex-Optimization-Stephen-Boyd/dp/0521833787). In scikit-learn, `SGDClassifier` and `SGDRegressor` in `sklearn.linear_model` support incremental training via `partial_fit`. Here we'll use Vowpal Wabbit (VW), which combines online learning with feature hashing.

## 2. Categorical feature processing

### 2.1. Integer encoding

Linear models need numerical inputs. How can we represent categories such as occupations or days of the week? We'll compare two approaches on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing). The target is 1 if the client subscribed to a term deposit and 0 otherwise.

```{code-cell} ipython3
df = pd.read_csv(os.path.join(DATA_PATH, "bank_train.csv"))
labels = pd.read_csv(os.path.join(DATA_PATH, "bank_train_target.csv"), header=None)[0]
df.head()
```

We'll use only the ten categorical columns for this comparison. We'll fit both encoders on the same training rows and evaluate the classifiers on the same held-out rows. Stratification keeps the class proportions similar in the two sets.

```{code-cell} ipython3
categorical = df.select_dtypes(exclude="number")
X_train, X_test, y_train, y_test = train_test_split(
    categorical, labels, random_state=17, stratify=labels
)
X_train["education"].value_counts().plot.barh();
```

The simplest approach is to assign each category an integer. Use `OrdinalEncoder` for feature columns; `LabelEncoder` is designed for the target vector. We reserve −1 for categories not seen during training.

```{code-cell} ipython3
ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
```

`fit_transform` learns the category mappings and applies them to the training data. `transform` uses those same mappings on the test data. Let's inspect the mapping for `education`.

```{code-cell} ipython3
ordinal_train = pd.DataFrame(ordinal_encoder.fit_transform(X_train), columns=X_train.columns)
ordinal_test = pd.DataFrame(ordinal_encoder.transform(X_test), columns=X_test.columns)
education_index = X_train.columns.get_loc("education")
print(dict(enumerate(ordinal_encoder.categories_[education_index])))
ordinal_train["education"].value_counts().plot.barh();
```

```{code-cell} ipython3
ordinal_train.head()
```

We've introduced an ordering even where none exists. For example, we can now subtract one client's job code from another's:

```{code-cell} ipython3
ordinal_train.loc[1, "job"] - ordinal_train.loc[2, "job"]
```

Does this difference mean anything? Not really. But a linear model treats a unit increase in the job code as having the same effect on the log odds regardless of which two jobs are involved.

```{code-cell} ipython3
def logistic_regression_report(train_features, test_features, train_labels, test_labels):
    model = LogisticRegression(max_iter=1000).fit(train_features, train_labels)
    predictions = model.predict(test_features)
    print(classification_report(test_labels, predictions, digits=4))
    print(confusion_matrix(test_labels, predictions))


logistic_regression_report(ordinal_train, ordinal_test, y_train, y_test)
```

The model has about 89% accuracy, but it identifies only 1 of the 779 positive examples. A model that always predicts class 0 would have almost the same accuracy. Let's see what happens to recall for class 1 when we remove the artificial ordering.

### 2.2. One-hot encoding

For a feature with ten possible values, one-hot encoding creates ten indicator columns. For a known category, exactly one entry is 1 and the others are 0:

```{code-cell} ipython3
one_hot_example = pd.DataFrame([{i: 0 for i in range(10)}])
one_hot_example.loc[0, 6] = 1
one_hot_example
```

`OneHotEncoder` returns a sparse matrix by default. Here we'll use a dense matrix for easy inspection. With `handle_unknown="ignore"`, a previously unseen value produces all zeros in that feature's block of columns.

```{code-cell} ipython3
onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
```

```{code-cell} ipython3
onehot_train = onehot_encoder.fit_transform(X_train)
onehot_test = onehot_encoder.transform(X_test)
pd.DataFrame(onehot_train, columns=onehot_encoder.get_feature_names_out()).head()
```

We now have 53 columns, one for each distinct feature–value pair observed during training. Let's fit the same logistic regression model again:

```{code-cell} ipython3
logistic_regression_report(onehot_train, onehot_test, y_train, y_test)
```

This time we identify 141 of the 779 positive examples. Recall has improved to about 18%, but we still miss most subscribers.

### 2.3. Hashing trick

One-hot encoding needs a vocabulary of categories. Even if we ignore unseen values, it takes memory to store the mapping, and we can't give new categories their own columns without changing the feature space.

The **hashing trick** maps values directly to a fixed number of columns without first building a vocabulary. We'll use scikit-learn's `murmurhash3_32` with a fixed seed. Unlike Python's built-in `hash` for strings, this gives consistent results across processes.

```{code-cell} ipython3
def feature_hash(s):
    return murmurhash3_32(s, seed=0, positive=True)


for s in ("university.degree", "high.school", "illiterate"):
    print(s, "->", feature_hash(s))
```

Taking the remainder modulo 25 restricts the column indices to 0 through 24:

```{code-cell} ipython3
hash_space = 25
for s in ("university.degree", "high.school", "illiterate"):
    print(s, "->", feature_hash(s) % hash_space)
```

Imagine a single student who received a call on Monday. We'll represent all three attributes in the same 25 columns. If two features land in the same column, their contributions add up.

```{code-cell} ipython3
hashing_example = pd.DataFrame([{i: 0.0 for i in range(hash_space)}])
for s in ("job=student", "marital=single", "day_of_week=mon"):
    column = feature_hash(s) % hash_space
    print(s, "->", column)
    hashing_example.loc[0, column] += 1
hashing_example
```

Notice that we hash the **feature name and value together**. Otherwise, the value `no` for `housing` and `loan` would always map to the same column.

```{code-cell} ipython3
for s in ("housing=no", "loan=no"):
    print(s, "->", feature_hash(s) % hash_space)
```

Different inputs can still map to the same column. This is called a **collision**. With uniform hashing into $m$ columns, any given pair of distinct inputs collides with probability $1/m$ under the assumption that their hash values are independent. With millions of features, some collisions are likely even when $m$ is large.

<div align="center">
<img src="../../_static/img/topic08/hash_trick_wtf.jpeg" alt="A puzzled reaction to the hashing trick">
</div>

Why accept collisions? We can process a stream without storing millions of category names. But forcing unrelated features to share a weight can hurt accuracy. Choose the hash space size by balancing memory use against validation performance. See [Booking.com's analysis of hash collisions](https://booking.ai/dont-be-tricked-by-the-hashing-trick-192a6aae3087) for an example.

## 3. Vowpal Wabbit

[Vowpal Wabbit](https://github.com/VowpalWabbit/vowpal_wabbit) (VW) supports online learning on large, high-dimensional datasets. Its built-in feature hashing makes it particularly useful for text classification.

The following examples use the Vowpal Wabbit command-line program. Make sure `vw` is installed and on your `PATH`. We'll run it in the directory containing our data files, show its output and stop if a command fails. For example, `run_vw("--help")` runs `vw --help`.

```{code-cell} ipython3
def run_vw(*args, stdin=None):
    result = subprocess.run(
        ["vw", *args], cwd=PATH_TO_WRITE_DATA, input=stdin, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
    )
    return result.stdout


print("\n".join(run_vw("--help").splitlines()[:10]))
```

Vowpal Wabbit reads data from files or from the standard input stream (stdin) with the following format:

`[Label] [Importance] [Tag]|Namespace Features |Namespace Features ... |Namespace Features`

`Namespace=String[:Value]`

`Features=(String[:Value] )*`

Here `[]` denotes optional elements, and `(...)*` means zero or more occurrences.

- **Label** is the target: typically 1 or −1 for binary classification, or a real number for regression.
- **Importance** is a number. It denotes the sample weight during training. Setting this helps when working with imbalanced data.
- **Tag** is a string without spaces. It is the "name" of the sample that VW saves upon prediction. In order to separate Tag from Importance, it is better to start Tag with the ' character.
- **Namespace** is for creating different feature spaces.
- **Features** are the inputs within a namespace. A feature has value 1 by default; `feature:0.1` sets its value to 0.1.


The following string matches the VW format:

```
1 1.0 |Subject WHAT car is this |Organization University of Maryland:0.5 College Park
```


Let's check the format by running VW with this training sample:


```{code-cell} ipython3
sample = "1 1.0 |Subject WHAT car is this |Organization University of Maryland:0.5 College Park"
print(run_vw(stdin=sample + "\n"))
```

We'll use the [20 Newsgroups dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset), a collection of posts from 20 different Usenet discussion groups.

### 3.1. Newsgroup posts: binary classification

For this demonstration, we'll split the training subset returned by `fetch_20newsgroups` by default. Our scores aren't directly comparable to results on the official test set.

```{code-cell} ipython3
newsgroups = fetch_20newsgroups(data_home=PATH_TO_WRITE_DATA)
```


```{code-cell} ipython3
newsgroups["target_names"]
```

Let's look at the first document in this collection:


```{code-cell} ipython3
text = newsgroups["data"][0]
target = newsgroups["target_names"][newsgroups["target"][0]]

print("-----")
print(target)
print("-----")
print(text.strip())
print("----")
```


We'll lowercase each post and keep tokens of at least three word characters. We won't stem or lemmatize the words. The optional label lets us use the same function for both training and unlabeled test examples.


```{code-cell} ipython3
def to_vw_format(document, label=None):
    label_text = "" if label is None else str(label)
    tokens = re.findall(r"\w{3,}", document.lower())
    return f"{label_text} |text {' '.join(tokens)}\n"


to_vw_format(text, 1 if target == "rec.autos" else -1)
```



We'll label posts in **rec.autos** as positive and all others as negative. We'll then split the data into training and test sets and write them to separate files:


```{code-cell} ipython3
all_documents = newsgroups["data"]
all_targets = [
    1 if newsgroups["target_names"][target] == "rec.autos" else -1
    for target in newsgroups["target"]
]
```


```{code-cell} ipython3
train_documents, test_documents, train_labels, test_labels = train_test_split(
    all_documents, all_targets, random_state=7
)

with open(os.path.join(PATH_TO_WRITE_DATA, "20news_train.vw"), "w") as vw_train_data:
    for text, target in zip(train_documents, train_labels):
        vw_train_data.write(to_vw_format(text, target))
with open(os.path.join(PATH_TO_WRITE_DATA, "20news_test.vw"), "w") as vw_test_data:
    for text in test_documents:
        vw_test_data.write(to_vw_format(text))
```

Now, we pass the created training file to Vowpal Wabbit. We train a linear classifier with hinge loss, the loss used by a linear SVM. The trained model will be saved in the `20news_model.vw` file:


```{code-cell} ipython3
print(run_vw("-d", "20news_train.vw", "--loss_function", "hinge", "-f", "20news_model.vw"))
```

Notice how VW's reported average loss decreases during training. On the first pass, VW predicts each example **before** using it to update the model. This running loss describes a changing model, not the final model's performance on an independent test set. See the [guide to VW's diagnostic output](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/cmd_linear_regression.html#vowpal-wabbit-output). To suppress the output, use `--quiet`.

Now apply the trained model in test-only mode (`-t`) and save the predictions with `-p`:

```{code-cell} ipython3
print(run_vw("-i", "20news_model.vw", "-t", "-d", "20news_test.vw",
             "-p", "20news_test_predictions.txt"))
```

Now we load our predictions, compute AUC, and plot the ROC curve:


```{code-cell} ipython3
with open(os.path.join(PATH_TO_WRITE_DATA, "20news_test_predictions.txt")) as pred_file:
    test_prediction = [float(label) for label in pred_file.readlines()]

auc = roc_auc_score(test_labels, test_prediction)
fpr, tpr, _ = roc_curve(test_labels, test_prediction)


plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title(f"Test ROC AUC = {auc:.4f}")
plt.axis([-0.05, 1.05, -0.05, 1.05]);
```

A high ROC AUC means that the model ranks posts about cars above most other posts. Headers and signatures can reveal the newsgroup, so this score may overstate how well the model would classify the message body alone.

### 3.2. Newsgroup posts: multiclass classification

Now we'll predict the newsgroup itself. We'll use the default one-based class labels for VW's `--oaa` mode. `LabelEncoder` maps the targets to integers from 0 to $K-1$, so we add 1 to get labels from 1 to $K$ (20 here). The original labels in this particular dataset already start at 0, so adding 1 alone would also work.

```{code-cell} ipython3
all_documents = newsgroups["data"]
topic_encoder = LabelEncoder()
all_targets_mult = topic_encoder.fit_transform(newsgroups["target"]) + 1
```

Using the same random seed gives us the same split of documents, now with labels from 1 to 20.


```{code-cell} ipython3
train_documents, test_documents, train_labels_mult, test_labels_mult = train_test_split(
    all_documents, all_targets_mult, random_state=7
)

with open(os.path.join(PATH_TO_WRITE_DATA, "20news_train_mult.vw"), "w") as vw_train_data:
    for text, target in zip(train_documents, train_labels_mult):
        vw_train_data.write(to_vw_format(text, target))
with open(os.path.join(PATH_TO_WRITE_DATA, "20news_test_mult.vw"), "w") as vw_test_data:
    for text in test_documents:
        vw_test_data.write(to_vw_format(text))
```

We pass `--oaa 20` (one against all) to train one binary classifier per class. Here are some parameters worth tuning on a validation set (see the [VW tutorial](https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Tutorial)):

- `-l` sets the learning rate (default 0.5).
- `--power_t` controls the exponent used in learning rate decay (default 0.5).
- `--loss_function` selects the [loss function](https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Loss-functions).
- `--l1` sets the strength of L1 regularization (default 0). It is different from `-l 1`, which sets the learning rate to 1.

We can also automate parameter tuning with [Hyperopt](https://github.com/hyperopt/hyperopt).

```{code-cell} ipython3
print(run_vw("--oaa", "20", "-d", "20news_train_mult.vw", "-f", "20news_model_mult.vw",
             "--loss_function", "hinge"))
```

```{code-cell} ipython3
print(run_vw("-i", "20news_model_mult.vw", "-t", "-d", "20news_test_mult.vw",
             "-p", "20news_test_predictions_mult.txt"))
```

```{code-cell} ipython3
with open(
    os.path.join(PATH_TO_WRITE_DATA, "20news_test_predictions_mult.txt")
) as pred_file:
    test_prediction_mult = [float(label) for label in pred_file.readlines()]
```

```{code-cell} ipython3
accuracy_score(test_labels_mult, test_prediction_mult)
```

The first row of the confusion matrix corresponds to `alt.atheism`. Which other topics does the model predict for those posts, and how often?


```{code-cell} ipython3
M = confusion_matrix(test_labels_mult, test_prediction_mult)
for i, count in enumerate(M[0, 1:], start=1):
    if count:
        print(newsgroups["target_names"][i], count)
```


### 3.3. IMDb movie reviews

We'll classify movie reviews as positive or negative using the [IMDb dataset](https://ai.stanford.edu/~amaas/data/sentiment/) from {ref}`Topic 4, Part 4 <topic04_part4>`. We'll use `sklearn.datasets.load_files` to read the labeled reviews as UTF-8 text.

```{code-cell} ipython3
import tarfile
from io import BytesIO

import requests

url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def load_imdb_dataset(extract_path=PATH_TO_WRITE_DATA, overwrite=False):
    # Reuse an existing download.
    if (
        os.path.isfile(os.path.join(extract_path, "aclImdb", "README"))
        and not overwrite
    ):
        print("IMDB dataset is already in place.")
        return

    print("Downloading the dataset from:  ", url)
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    with tarfile.open(mode="r:gz", fileobj=BytesIO(response.content)) as tar:
        tar.extractall(extract_path, filter="data")


# Reuse Topic 4’s copy when available.
imdb_root = "../../_static/data/"
if not os.path.isfile(os.path.join(imdb_root, "aclImdb", "README")):
    imdb_root = PATH_TO_WRITE_DATA
load_imdb_dataset(imdb_root)
```


Load the training texts and labels, excluding the unlabeled reviews.


```{code-cell} ipython3
PATH_TO_IMDB = os.path.join(imdb_root, "aclImdb")

reviews_train = load_files(
    os.path.join(PATH_TO_IMDB, "train"), categories=["pos", "neg"], encoding="utf-8"
)

text_train, y_train = reviews_train.data, reviews_train.target
```


```{code-cell} ipython3
print(f"Number of training documents: {len(text_train)}")
print(np.bincount(y_train))
```


Do the same for the test set.


```{code-cell} ipython3
reviews_test = load_files(os.path.join(PATH_TO_IMDB, "test"), categories=["pos", "neg"], encoding="utf-8")
text_test, y_test = reviews_test.data, reviews_test.target
```


```{code-cell} ipython3
print(f"Number of test documents: {len(text_test)}")
print(np.bincount(y_test))
```

Take a look at examples of reviews and their corresponding labels.


```{code-cell} ipython3
text_train[0]
```

```{code-cell} ipython3
y_train[0]  # good review
```

```{code-cell} ipython3
text_train[1]
```



```{code-cell} ipython3
y_train[1]  # bad review
```

```{code-cell} ipython3
to_vw_format(text_train[1], 1 if y_train[1] == 1 else -1)
```

Now, we prepare training (`movie_reviews_train.vw`), validation (`movie_reviews_valid.vw`), and test (`movie_reviews_test.vw`) sets for Vowpal Wabbit. We use 70% of the shuffled training reviews for fitting and 30% for validation. The official test set stays separate.


```{code-cell} ipython3
train_share = int(0.7 * len(text_train))
train, valid = text_train[:train_share], text_train[train_share:]
train_labels, valid_labels = y_train[:train_share], y_train[train_share:]
```


```{code-cell} ipython3
len(train_labels), len(valid_labels)
```


```{code-cell} ipython3
with open(
    os.path.join(PATH_TO_WRITE_DATA, "movie_reviews_train.vw"), "w"
) as vw_train_data:
    for text, target in zip(train, train_labels):
        vw_train_data.write(to_vw_format(text, 1 if target == 1 else -1))
with open(
    os.path.join(PATH_TO_WRITE_DATA, "movie_reviews_valid.vw"), "w"
) as vw_train_data:
    for text, target in zip(valid, valid_labels):
        vw_train_data.write(to_vw_format(text, 1 if target == 1 else -1))
with open(os.path.join(PATH_TO_WRITE_DATA, "movie_reviews_test.vw"), "w") as vw_test_data:
    for text in text_test:
        vw_test_data.write(to_vw_format(text))
```


```{code-cell} ipython3
def show_examples(filename):
    with open(os.path.join(PATH_TO_WRITE_DATA, filename)) as data:
        print(data.readline(), data.readline(), sep="")


show_examples("movie_reviews_train.vw")
```

```{code-cell} ipython3
show_examples("movie_reviews_valid.vw")
```

```{code-cell} ipython3
show_examples("movie_reviews_test.vw")
```

**Train a unigram model** with these arguments:

- `-d`: path to the training examples.
- `--loss_function`: hinge loss, as in the newsgroup example.
- `-f`: path for saving the trained model. Despite the `.vw` extension, this is a binary model file, not a text file of examples.

```{code-cell} ipython3
run_vw("-d", "movie_reviews_train.vw", "--loss_function", "hinge",
       "-f", "movie_reviews_model.vw", "--quiet");
```

Next, predict on the validation set:

- `-i`: load the trained model.
- `-d`: read the validation examples.
- `-p`: write the predictions to a text file.
- `-t`: disable learning. VW can still use labels to compute a loss.

```{code-cell} ipython3
run_vw("-i", "movie_reviews_model.vw", "-t", "-d", "movie_reviews_valid.vw",
       "-p", "movie_valid_pred.txt", "--quiet");
```

With hinge loss, VW returns decision scores, not probabilities. Use the scores directly for ROC AUC and threshold them at zero for accuracy.

```{code-cell} ipython3
def review_metrics(filename, labels):
    scores = np.loadtxt(os.path.join(PATH_TO_WRITE_DATA, filename))
    print(f"Accuracy: {accuracy_score(labels, scores > 0):.3f}")
    print(f"ROC AUC: {roc_auc_score(labels, scores):.3f}")


review_metrics("movie_valid_pred.txt", valid_labels)
```

**Add bigrams.** A pair of consecutive words can convey information that individual words miss. For instance, “not good” is very different from “good”. Let's try `--ngram 2` and compare validation results before looking at the test set.

```{code-cell} ipython3
run_vw("-d", "movie_reviews_train.vw", "--loss_function", "hinge", "--ngram", "2",
       "-f", "movie_reviews_model2.vw", "--quiet");
```

```{code-cell} ipython3
run_vw("-i", "movie_reviews_model2.vw", "-t", "-d", "movie_reviews_valid.vw",
       "-p", "movie_valid_pred2.txt", "--quiet");
```

```{code-cell} ipython3
review_metrics("movie_valid_pred2.txt", valid_labels)
```

Adding bigrams improves both validation metrics. Now that we've made our choice, let's report the test scores for the baseline and the selected model without further tuning.

```{code-cell} ipython3
run_vw("-i", "movie_reviews_model.vw", "-t", "-d", "movie_reviews_test.vw",
       "-p", "movie_test_pred.txt", "--quiet");
```

```{code-cell} ipython3
review_metrics("movie_test_pred.txt", y_test)
```

```{code-cell} ipython3
run_vw("-i", "movie_reviews_model2.vw", "-t", "-d", "movie_reviews_test.vw",
       "-p", "movie_test_pred2.txt", "--quiet");
```

```{code-cell} ipython3
review_metrics("movie_test_pred2.txt", y_test)
```

On this split with VW 9.10, adding bigrams raises test accuracy from 0.880 to 0.889 and ROC AUC from 0.940 to 0.952. The gains are modest, but they agree with the validation results.

### 3.4. Classifying gigabytes of Stack Overflow questions

This section has moved to [Kaggle](https://www.kaggle.com/code/kashnitsky/topic-8-online-learning-and-vowpal-wabbit).


## 4. Useful resources
- The article as an interactive [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/topic-8-online-learning-and-vowpal-wabbit)
- ["Training while reading"](https://www.kaggle.com/code/kashnitsky/training-while-reading-vowpal-wabbit-starter) - an example of the Python wrapper usage
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- Official VW [documentation](https://github.com/VowpalWabbit/vowpal_wabbit/wiki) on GitHub
- ["Awesome Vowpal Wabbit"](https://github.com/VowpalWabbit/vowpal_wabbit/wiki/Awesome-Vowpal-Wabbit) Wiki
- [Don’t be tricked by the Hashing Trick](https://booking.ai/dont-be-tricked-by-the-hashing-trick-192a6aae3087) - how hash collisions depend on the size of the feature and hash spaces and affect model performance
- ["Numerical Computation" chapter](https://www.deeplearningbook.org/contents/numerical.html) of the [Deep Learning book](https://www.deeplearningbook.org/)
- ["Convex Optimization" by Stephen Boyd and Lieven Vandenberghe](https://www.amazon.com/Convex-Optimization-Stephen-Boyd/dp/0521833787)
- "Command-line Tools can be 235x Faster than your Hadoop Cluster" [post](https://adamdrake.com/command-line-tools-can-be-235x-faster-than-your-hadoop-cluster.html)
- Benchmarking various ML algorithms on Criteo 1TB dataset on [GitHub](https://github.com/rambler-digital-solutions/criteo-1tb-benchmark)
- [VW on FastML.com](https://fastml.com/blog/categories/vw/)
