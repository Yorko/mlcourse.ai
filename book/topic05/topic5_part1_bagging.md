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

(topic05_part1)=

# Topic 5. Ensembles and random forest. Part 1. Bagging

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

In previous articles, you explored different classification algorithms as well as techniques that can be used to properly validate and evaluate the quality of your models.

Suppose you have tried several models and are struggling to improve on the most accurate one. Could you do better by combining their predictions? This is the idea behind *ensembles*.

An *ensemble* is a set of elements that collectively contribute to a whole. A familiar example is a musical ensemble, which blends the sounds of several musical instruments to create harmony, or architectural ensembles, which are a set of buildings designed as a unit. In ensembles, the (whole) harmonious outcome is more important than the performance of any individual part.

## 1. Ensembles

[Condorcet's jury theorem](https://en.wikipedia.org/wiki/Condorcet%27s_jury_theorem) (1785) describes majority voting. Suppose an odd number of jurors vote independently, each with the same probability $p$ of choosing the correct verdict. As we add jurors in pairs, the probability of a correct majority tends to one if $p>0.5$ and to zero if $p<0.5$. At $p=0.5$ it stays at one half.

Let's write an analytic expression for this theorem:

- $\large N$ is the total number of jurors;
- $\large m$ is a minimal number of jurors that would make a majority, that is $\large m = \lfloor N/2\rfloor + 1$;
- $\large {N \choose i}$ is the number of $\large i$-combinations from a set with $\large N$ elements.
- $\large p$ is the probability of the correct decision by a juror;
- $\large \mu$ is the probability of the correct decision by the whole jury.

Then:

$$ \large \mu = \sum_{i=m}^{N}{N\choose i}p^i(1-p)^{N-i} $$

For odd $N\geq 3$ and $0.5 < p < 1$, the majority is more likely to be correct than a single juror: $\mu>p$. This guarantee relies on independence; models that always make the same mistakes gain nothing from a vote.

Let's look at another example of ensembles: an observation known as the [wisdom of the crowd](https://en.wikipedia.org/wiki/Wisdom_of_the_crowd). <img src="../../_static/img/topic5_bull.png" style="float: right; width: 15%;" alt="Ox"> In 1906, [Francis Galton](https://en.wikipedia.org/wiki/Francis_Galton) visited a country fair in Plymouth where he saw a contest being held for farmers. About 800 participants tried to estimate the dressed weight of an ox. The mean estimate was 1,197 pounds, just one pound below the measured weight of 1,198 pounds.


A similar idea for error reduction was adopted in the field of Machine Learning.

## 2. Bootstrapping

*Bagging* (also known as [Bootstrap aggregation](https://en.wikipedia.org/wiki/Bootstrap_aggregating)) is one of the first and most basic ensemble techniques. It was proposed by [Leo Breiman](https://en.wikipedia.org/wiki/Leo_Breiman) in a 1994 technical report, later published in 1996. Bagging is based on the statistical method of [bootstrapping](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29), which makes the evaluation of many statistics of complex models feasible.

The bootstrap method goes as follows. Let there be a sample $\large X$ of size $\large N$. We can make a new sample from the original sample by drawing $\large N$ elements from the latter randomly and uniformly, with replacement. In other words, we select a random element from the original sample of size $\large N$ and do this $\large N$ times. All elements are equally likely to be selected, thus each element is drawn with the equal probability $\large \frac{1}{N}$.

Let's say we are drawing balls from a bag one at a time. At each step, the selected ball is put back into the bag so that the next selection is made equiprobably i.e. from the same number of balls $\large N$. Note that, because we put the balls back, there may be duplicates in the new sample. Let's call this new sample $\large X_1$.

Repeating the procedure $M$ times gives us $M$ *bootstrap samples* $X_1, \dots, X_M$. We can use the variation of a statistic across these samples to estimate its sampling uncertainty. Resampling does not create new independent observations.

![Resampling observations with replacement](../../_static/img/topic5_bootstrap_eng.png)

For our example, we'll use the familiar `telecom_churn` dataset. Previously, when we discussed feature importance, we saw that one of the most important features in this dataset is the number of calls to customer service. Let's visualize the data and look at the distribution of this feature.


```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd

import seaborn as sns
sns.set_theme()
from matplotlib import pyplot as plt
%config InlineBackend.figure_format = 'retina'
```


```{code-cell} ipython3
# Prefer the local copy when running from this directory in the course repository.
DATA_PATH = "../../../data/"
if not Path(DATA_PATH, "telecom_churn.csv").is_file():
    DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
telecom_data = pd.read_csv(DATA_PATH + "telecom_churn.csv")

sns.histplot(
    data=telecom_data, x="Customer service calls", hue="Churn",
    discrete=True, stat="probability", common_norm=False, multiple="dodge",
)
plt.xlabel("Number of calls")
plt.ylabel("Proportion within each group");
```

Customers who churned tend to make more calls. Normalizing each group separately lets us compare their distributions despite the different group sizes. The sample means are our point estimates. To estimate their uncertainty, we'll draw 1,000 bootstrap samples within each group and take the 2.5th and 97.5th percentiles of the resulting means.

```{code-cell} ipython3
def get_bootstrap_samples(data, n_samples):
    """Generate bootstrap samples using the bootstrap method."""
    indices = np.random.randint(0, len(data), (n_samples, len(data)))
    samples = data[indices]
    return samples


def stat_intervals(stat, alpha):
    """Produce an interval estimate."""
    boundaries = np.percentile(stat, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)])
    return boundaries


# Save the data about the loyal and former customers to split the dataset
loyal_calls = telecom_data.loc[
    ~telecom_data["Churn"], "Customer service calls"
].values
churn_calls = telecom_data.loc[
    telecom_data["Churn"], "Customer service calls"
].values

# Set the seed for reproducibility of the results
np.random.seed(0)

# Generate the samples using bootstrapping and calculate the mean for each of them
loyal_mean_scores = [
    np.mean(sample) for sample in get_bootstrap_samples(loyal_calls, 1000)
]
churn_mean_scores = [
    np.mean(sample) for sample in get_bootstrap_samples(churn_calls, 1000)
]

# Print the resulting interval estimates
print(
    "Service calls from loyal: mean interval", stat_intervals(loyal_mean_scores, 0.05)
)
print(
    "Service calls from churn: mean interval", stat_intervals(churn_mean_scores, 0.05)
)
```

For the interpretation of confidence intervals, you can address [this](https://www.graphpad.com/guides/prism/7/statistics/stat_more_about_confidence_interval.htm?toc=0&printWindow) concise note or any course on statistics. A 95% confidence interval estimates a population mean, not the range of 95% of individual observations. If we repeatedly sampled customers and constructed intervals this way, we'd expect roughly 95% of them to cover the true mean under suitable sampling assumptions. The non-churn group has more customers (2,850 versus 483) and less variable call counts. Its interval, about 1.41–1.49 calls, is narrower than the 2.06–2.40 interval for customers who left. This comparison alone cannot tell us why customers left.

## 3. Bagging

Now that you've grasped the idea of bootstrapping, we can move on to *bagging*.

Given a training set $X$, draw bootstrap samples $X_1,\dots,X_M$. Train a model $a_i$ on each sample. For regression the final prediction is the mean:

$$a(x) = \frac{1}{M}\sum_{i=1}^M a_i(x).$$

For classification, we can take a majority vote or average the predicted class probabilities and choose the class with the highest average. These rules need not give the same result.

The picture below illustrates this algorithm:

<img src="../../_static/img/topic5_bagging.png" alt="Combining models trained on bootstrap samples"/>

Consider $n$ regression models $b_1(x),\dots,b_n(x)$, a target function $y(x)$ and inputs sampled from $p(x)$. For now, we measure errors relative to this fixed function, not noisy observations. Define each model's error as follows:

$$\large \varepsilon_i(x) = b_i(x) - y(x), \quad i = 1, \dots, n$$

Its mean squared error is:

$$\large \E_x\left[\left(b_i(x) - y(x)\right)^{2}\right] = \E_x\left[\varepsilon_i^{2}(x)\right].$$

The average of these individual mean squared errors is:

$$ \large \E_1 = \frac{1}{n} \E_x\left[ \sum_{i=1}^n \varepsilon_i^{2}(x)\right]$$

We'll assume that the errors are unbiased and uncorrelated, that is:

$$\large \begin{array}{rcl} \E_x\left[\varepsilon_i(x)\right] &=& 0, \\
\E_x\left[\varepsilon_i(x)\varepsilon_j(x)\right] &=& 0, \quad i \neq j. \end{array}$$

Now, let's construct a new regression function that will average the values from the individual functions:

$$\large a(x) = \frac{1}{n}\sum_{i=1}^{n}b_i(x)$$

Let's find its mean squared error:

$$\begin{aligned}
\E_n &= \E_x\left[\left(\frac{1}{n}\sum_{i=1}^{n}b_i(x)-y(x)\right)^2\right] \\
&= \E_x\left[\left(\frac{1}{n}\sum_{i=1}^{n}\varepsilon_i(x)\right)^2\right] \\
&= \frac{1}{n^2}\E_x\left[\sum_{i=1}^{n}\varepsilon_i^2(x) + \sum_{i \neq j}\varepsilon_i(x)\varepsilon_j(x)\right] \\
&= \frac{1}{n}\E_1.
\end{aligned}$$

Under these assumptions, averaging reduces mean squared error by a factor of $n$. In practice, models trained on overlapping data often have positively correlated errors, so the reduction can be much smaller.

From our previous lesson, let's recall the components of expected squared prediction error at a fixed input $\vec{x}$. Here $y=f(\vec{x})+\varepsilon$, where the test noise has mean zero and variance $\sigma^2$ and is independent of the training data:

$$\large \begin{array}{rcl}
\Err\left(\vec{x}\right) &=& \E\left[\left(y - \hat{f}\left(\vec{x}\right)\right)^2\right] \\
&=& \sigma^2 + f^2 + \Var\left(\hat{f}\right) + \E\left[\hat{f}\right]^2 - 2f\E\left[\hat{f}\right] \\
&=& \left(f - \E\left[\hat{f}\right]\right)^2 + \Var\left(\hat{f}\right) + \sigma^2 \\
&=& \Bias\left(\hat{f}\right)^2 + \Var\left(\hat{f}\right) + \sigma^2
\end{array}$$

Averaging can reduce the variance of an unstable predictor, such as a deep tree. It does not remove irreducible noise or guarantee that the ensemble won't overfit. The gain depends on how much the individual errors cancel out.

The `scikit-learn` library supports bagging with meta-estimators `BaggingRegressor` and `BaggingClassifier`. You can use most of the algorithms as a base.

Let's examine how bagging works in practice and compare it with a decision tree. For this, we will use an example from [sklearn's documentation](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html).

![Bias and variance for a tree and a bagged ensemble](../../_static/img/topic5_tree_vs_bagging_eng.png)

In the illustrated run, the tree's estimated squared bias, variance, and noise contributions sum to $0.0003 + 0.0152 + 0.0098 = 0.0253$. With bagging, the corresponding sum is $0.0004 + 0.0092 + 0.0098 = 0.0194$. The decrease in variance more than offsets the small increase in squared bias.

Bagging works best when changing the training sample noticeably changes the fitted model. On large datasets, drawing smaller samples can also save computation, but the individual models may become less accurate.

## 4. Out-of-bag error

When trees are trained on bootstrap samples, we can estimate generalization error using observations each tree did not see. This is called *out-of-bag* (OOB) evaluation. It is not guaranteed to be unbiased, particularly when we use the same estimates for tuning. A separate test set is still useful for evaluating the selected model.

Random trees are constructed using different bootstrap samples of the original dataset. Approximately 37% of inputs are left out of a particular bootstrap sample and are not used in the construction of the $\large k$-th tree.

For a dataset of size $\ell$, any particular observation has probability $1/\ell$ of being selected on each independent draw. The probability of missing it on **all** $\ell$ draws is $(1 - 1/\ell)^\ell$, which approaches $1/e\approx 0.368$ as $\ell$ grows. Thus a bootstrap sample of size $\ell$ typically includes about 63% of the original observations at least once.

Let's visualize how Out-of-Bag Error (or OOBE) estimation works:

![One tree and its out-of-bag predictions](../../_static/img/topic5_oob.png)

The top panel shows the original dataset. The lower left shows the distinct observations used to fit one tree; the lower right shows its OOB observations. Four of the 15 OOB observations are misclassified, giving this tree an OOB accuracy of $11/15\approx 73.33\%$.

For the **forest's** OOB error, aggregate predictions first:

1. For each observation, identify the trees whose bootstrap samples omitted it.
2. Combine those trees' predictions using the forest's voting or probability-averaging rule.
3. Compare the predicted class with the true label. Average the error indicators over observations with at least one OOB prediction. With too few trees, some observations may have none.

For further elaboration, see also visualizations in [this Wikipedia article](https://en.wikipedia.org/wiki/Out-of-bag_error).

## 5. Useful resources
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- mlcourse.ai [lecture](https://www.youtube.com/watch?v=neXJL-AqI_c) on Random Forest
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-5-ensembles-of-algorithms-and-random-forest-8e05246cbba7) based on this notebook
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/324402/) on Habr.com with approximately the same material. And a [lecture](https://youtu.be/G0DmuuFeC30) on YouTube
- Chapter 15 of the book “[Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)” by Jerome H. Friedman, Robert Tibshirani, and Trevor Hastie.
- More about practical applications of random forests and other algorithms can be found in the [official documentation](https://scikit-learn.org/stable/modules/ensemble.html) of `scikit-learn`.
- For a more in-depth discussion of variance and decorrelation of random forests, see the [original paper](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).
