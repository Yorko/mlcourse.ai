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

(topic04_part2)=


# Topic 4. Linear Classification and Regression
## Part 2. Linear Classification


```{figure} /_static/img/ods_stickers.jpg
```

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Nerses Bagiyan](https://www.linkedin.com/in/nersesbagiyan/), [Yulia Klimushina](https://www.linkedin.com/in/yuliya-klimushina-7168a9139), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

## Article outline

```{contents}
```

## 1. Linear Classifier

The basic idea behind a linear classifier is that two target classes can be separated by a hyperplane in the feature space. If this can be done without error, the training set is called *linearly separable*.

```{figure} /_static/img/topic4_linear_classifier.png
:width: 480px
```

We have already seen linear regression and ordinary least squares (OLS). Let's consider binary classification with labels $+1$ (positive examples) and $-1$ (negative examples). One of the simplest linear classifiers takes the sign of a linear score:

$$a(\mathbf{x}) = \text{sign}(\mathbf{w}^\top\mathbf x),$$

where

- $\mathbf x=(1,x_1,\ldots,x_m)^\top$ is the feature vector augmented with a constant one;
- $\mathbf w=(w_0,w_1,\ldots,w_m)^\top$ is the vector of weights, including the intercept $w_0$;
- $\operatorname{sign}(z)$ returns $+1$ for positive scores and $-1$ for negative scores. We break ties at zero in favor of $+1$ here;
- $a(\mathbf x)$ is the predicted class for $\mathbf x$.

## 2. Logistic Regression as a Linear Classifier

Logistic regression is a special case of the linear classifier, but it has an added benefit of predicting a probability $p_+$ of assigning example $\mathbf{x}_i$ to the class "+":

$$
p_+ = P\left(y_i = 1 \mid \mathbf{x}_i, \mathbf{w}\right)
$$

Being able to predict not just a class but also its probability is important in many business problems. For example, in credit scoring let $+1$ mean that the borrower defaults. Sorting applicants by decreasing predicted default probability gives a scorecard from the highest to the lowest risk. Below is a toy example.

```{figure} /_static/img/topic4_toy_scorecard_eng.png
:width: 480px
```

The bank chooses a threshold $p_*$ for the **decision**, not for estimating the probability. In the picture, it declines applications with predicted default probability at least $0.15$: Jack at $0.45$ is declined and Larry at $0.13$ is approved. If the entire loan amount is lost on default, multiplying it by the default probability gives the expected loss. More generally, we multiply by the expected amount lost *given* default.

As in linear regression, we start with a real-valued score $b(\mathbf x)=\mathbf w^\top\mathbf x$. Unlike OLS, logistic regression fits the weights using a likelihood for the class labels. It maps the score to a probability in $(0,1)$ using the sigmoid $\sigma(z)=1/(1+\exp(-z))$. Why this particular function?

```{figure} /_static/img/topic4_sigmoid.png
:width: 480px
```

Let's denote the probability of an event $X$ by $P(X)$. Its **odds** are $O(X)=P(X)/(1-P(X))$, the ratio of the probabilities that the event happens and that it doesn't. For example, a probability of $0.75$ gives odds of $3$ to $1$. An *odds ratio*, in contrast, compares two sets of odds.

For $0<P(X)<1$, the odds range over all positive real numbers. Their natural logarithm, the **log odds** or *logit*, ranges over the entire real line. Logistic regression models this quantity as a linear function of the features.

Let's see how logistic regression will make a prediction $p_+ = P\left(y_i = 1 \mid \mathbf{x}_i, \mathbf{w}\right)$. (For now, let's assume that we have somehow obtained weights $\mathbf{w}$ i.e. trained the model. Later, we'll look at how it is done.)

**Step 1.** Calculate the score $z=w_0+w_1x_1+\cdots+w_mx_m=\mathbf w^\top\mathbf x$. At the usual probability threshold of $0.5$, the decision boundary is $z=0$.

**Step 2.** Interpret the score as the log odds: $\log O_+=z$. Exponentiating gives $O_+=\exp(z)$.

**Step 3.** Solve $O_+=p_+/(1-p_+)$ for $p_+$:

$$p_+=\frac{O_+}{1+O_+}=\frac{\exp(z)}{1+\exp(z)}=\frac{1}{1+\exp(-z)}=\sigma(\mathbf w^\top\mathbf x).$$

On the right we recognize the sigmoid. For a different threshold $0<p_*<1$, the boundary is still linear: $\mathbf w^\top\mathbf x=\log(p_* /(1-p_*))$. For the bank's threshold of $0.15$, the cutoff on the score is about $-1.735$.

So, logistic regression predicts the probability of assigning an example to the "+" class (assuming that we know the features and weights of the model) as a sigmoid transformation of a linear combination of the weight vector and the feature vector:

$$p_+(\mathbf{x}_i) = P\left(y_i = 1 \mid \mathbf{x}_i, \mathbf{w}\right) = \sigma(\mathbf{w}^\top\mathbf{x}_i).$$

Next, we will see how the model is trained. We will again rely on maximum likelihood estimation.

## 3. Maximum Likelihood Estimation and Logistic Regression

Now let's see how an optimization problem for logistic regression is obtained from the MLE, namely, minimization of the *logistic* loss function. We have just seen that logistic regression models the probability of assigning an example to the class "+" as:


$$p_+(\mathbf{x}_i) = P\left(y_i = 1 \mid \mathbf{x}_i, \mathbf{w}\right) = \sigma(\mathbf{w}^\top\mathbf{x}_i)$$

Then, for the class "-", the corresponding expression is as follows:

$$
p_-(\mathbf{x}_i)  = P\left(y_i = -1 \mid \mathbf{x}_i, \mathbf{w}\right)  = 1 - \sigma(\mathbf{w}^\top\mathbf{x}_i) = \sigma(-\mathbf{w}^\top\mathbf{x}_i)
$$

Both of these expressions can be cleverly combined into one (watch carefully, maybe you are being tricked):

$$P\left(y = y_i \mid \mathbf{x}_i, \mathbf{w}\right) = \sigma(y_i\mathbf{w}^\top\mathbf{x}_i)$$

The expression $M_i=M(\mathbf x_i)=y_i\mathbf w^\top\mathbf x_i$ is the **functional margin** of a labeled example. With the zero score threshold, a positive margin means a correct classification and a negative margin means an error. At zero, the prediction depends on our tie rule. We can compute the margin for any labeled example, not just the training data. It is not yet a geometric distance.

To understand exactly why we have come to such a conclusion, let us turn to the geometrical interpretation of the linear classifier.

First, I would recommend looking at a classic introductory problem in linear algebra: find the distance from point $A$ to the hyperplane $\mathbf w^\top\mathbf x=0$. Remember that our first coordinate is fixed at one: write $\mathbf x=(1,\mathbf u^\top)^\top$ and $\mathbf w=(w_0,\boldsymbol\beta^\top)^\top$. In the original feature space the plane is $w_0+\boldsymbol\beta^\top\mathbf u=0$, with normal vector $\boldsymbol\beta\ne\mathbf 0$.

<details>
<summary>Answer</summary>

For $\mathbf x_A=(1,\mathbf u_A^\top)^\top$, the perpendicular distance is

$$\rho(A)=\frac{|w_0+\boldsymbol\beta^\top\mathbf u_A|}{\|\boldsymbol\beta\|_2}=\frac{|\mathbf w^\top\mathbf x_A|}{\|\boldsymbol\beta\|_2}.$$

The absolute value makes this a distance rather than a signed distance. The intercept shifts the plane but does not enter the length of its normal. For example, the line in the sketch below is $x_2=4+x_1/3$. For $A=(0.5,8)$ the distance is $|3\cdot8-0.5-12|/\sqrt{10}\approx3.64$. The drawn segments in these sketches are schematic; use the formula rather than measuring their lengths.

</details>

```{figure} /_static/img/topic4_simple_linal_task.png
:width: 480px
```

For a fixed classifier, the larger $|\mathbf w^\top\mathbf x_i|$ is, the farther the point is from the plane. Multiplying all weights by a positive constant changes the functional margin but leaves the plane and the distance unchanged.

Hence the margin $M_i$ gives a sense of the model's “confidence” relative to the true class: the probability it assigns to that class is $\sigma(M_i)$.

- if the margin is large (in absolute value) and positive, the class label is set correctly, and the object is far away from the separating hyperplane i.e. classified confidently. See Point $x_3$ on the picture;
- if the margin is large and negative, the point is far on the wrong side of the plane. It could be mislabeled, or the classifier may simply fit this region poorly. See point $x_1$;
- if the margin is small in absolute value, the point is near the plane. Points $x_2$ and $x_4$ are both misclassified, but with smaller absolute margins than $x_1$.

```{figure} /_static/img/topic4_margin.png
:width: 480px
```

Let's now compute the likelihood of the data, i.e. the probability of observing the given vector of labels $\mathbf y$ conditional on the features $\mathbf X$. We assume independent, identically distributed examples (*i.i.d.*), so the conditional likelihood factors as

$$P\left(\mathbf{y} \mid \mathbf{X}, \mathbf{w}\right) = \prod_{i=1}^{\ell} P\left(y = y_i \mid \mathbf{x}_i, \mathbf{w}\right),$$

where $\ell$ is the length of data set $\mathbf{X}$ (number of rows).

As usual, let's take the logarithm of this expression because a sum is much easier to optimize than the product:

$$
\begin{aligned}
\log P(\mathbf y\mid\mathbf X,\mathbf w)
&=\log\prod_{i=1}^{\ell}\sigma(y_i\mathbf w^\top\mathbf x_i)\\
&=\sum_{i=1}^{\ell}\log\sigma(M_i)\\
&=\sum_{i=1}^{\ell}\log\frac{1}{1+\exp(-M_i)}\\
&=-\sum_{i=1}^{\ell}\log(1+\exp(-M_i)).
\end{aligned}
$$

Maximizing the likelihood is equivalent to minimizing the negative log-likelihood:

$$\mathcal L_{\log}(\mathbf X,\mathbf y,\mathbf w)=\sum_{i=1}^{\ell}\log\!\left(1+\exp(-y_i\mathbf w^\top\mathbf x_i)\right).$$

This is the *logistic loss* summed over all training examples. On strictly separable data, scaling a separating vector can drive this loss arbitrarily close to zero without reaching zero at finite weights.

Let's plot the per-example loss $L(M)=\log(1+\exp(-M))$ alongside *zero-one loss*, which charges one for an incorrect prediction and zero otherwise. For nonzero margins the latter is $[M<0]$, where brackets denote an indicator. At zero the loss depends on the tie rule. The red curve below uses **base-2** logarithms, so its value at zero is one.

```{figure} /_static/img/topic4_logloss_margin_eng.png
:width: 480px
```

Why use a surrogate? Zero-one loss is flat on either side of the decision boundary and discontinuous at zero, so its derivative is zero away from the jump and undefined at the jump. Logistic loss is smooth. For $M\leq 0$ we have $1+\exp(-M)\geq 2$, so the base-2 loss is at least one. Summing gives an upper bound on the number of mistakes, including any mistakes at ties:

$$
\begin{aligned}
\mathcal L_{0/1}(\mathbf X,\mathbf y,\mathbf w)
&=\sum_{i=1}^{\ell}[a(\mathbf x_i)\ne y_i]\\
&\leq\sum_{i=1}^{\ell}[M_i\leq 0]\\
&\leq\sum_{i=1}^{\ell}\log_2(1+\exp(-M_i))
=\frac{\mathcal L_{\log}(\mathbf X,\mathbf y,\mathbf w)}{\log 2}.
\end{aligned}
$$

Changing the log base rescales the loss and doesn't change its unregularized minimizer. The factor matters for the bound: the natural-log loss at zero is $\log 2\approx 0.693$, not one. By reducing the upper bound we hope to reduce the number of classification errors, though the two need not decrease together at every step.

## 4. $L_2$-Regularization of Logistic Loss
$L_2$ regularization of logistic regression is almost the same as in ridge regression. We add a penalty to the summed natural-log loss. As in the scikit-learn examples that follow, we penalize the slope coefficients $\boldsymbol\beta$ but not the intercept $w_0$:

$$\mathcal J(\mathbf X,\mathbf y,\mathbf w)=\mathcal L_{\log}(\mathbf X,\mathbf y,\mathbf w)+\frac{\lambda}{2}\|\boldsymbol\beta\|_2^2.$$

For $\lambda>0$, introduce the inverse regularization strength $C=1/\lambda$. Multiplying the whole objective by $C$ leaves the minimizer unchanged:

$$\widehat{\mathbf w}=\arg\min_{\mathbf w}\left[C\sum_{i=1}^{\ell}\log(1+\exp(-y_i\mathbf w^\top\mathbf x_i))+\frac{1}{2}\|\boldsymbol\beta\|_2^2\right].$$

Thus a larger $C$ means weaker regularization. In scikit-learn 1.10 the corresponding `LogisticRegression` parameter is `alpha`, with $\alpha=\lambda=1/C$ for this convention. If we average the loss instead of summing it, we must divide the penalty by $\ell$ as well to preserve the same solution.

Next, we'll look at an example that allows us to intuitively understand one of the interpretations of regularization.

## 5. Useful resources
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
