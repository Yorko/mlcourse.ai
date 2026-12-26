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

(topic04_part1)=


# Topic 4. Linear Classification and Regression
## Part 1. Ordinary Least Squares

```{figure} /_static/img/ods_stickers.jpg
```

Author: [Pavel Nesterov](https://www.linkedin.com/in/nesterovpavel/). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Yury Kashnitsky](https://yorko.github.io), [Nerses Bagiyan](https://www.linkedin.com/in/nersesbagiyan/), [Yulia Klimushina](https://www.linkedin.com/in/yuliya-klimushina-7168a9139), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.



## Article outline

```{contents}
```


## 1. Introduction
We will start studying linear models with linear regression. First, we specify a model relating the dependent variable $y$ to the explanatory factors (features). With $m$ features, the linear predictor is $w_0+\sum_{j=1}^m w_j x_j$. If we add a constant feature $x_0=1$ for each observation, we can pull the *intercept* (or *bias*) $w_0$ into the sum: $\sum_{j=0}^m w_j x_j=\mathbf w^\top\mathbf x$. For $n$ observations, we add a column of ones on the left of the feature matrix. Allowing for random errors, we define the model as follows:

$$\mathbf y = \mathbf X \mathbf w + \epsilon,$$

where

- $\mathbf w \in \mathbb{R}^{m+1}$ – is an $(m+1) \times 1$ column-vector of the model parameters (in machine learning, these parameters are often referred to as *weights*);
- $\mathbf X\in\mathbb R^{n\times(m+1)}$ is the design matrix, with row $i$ equal to $\mathbf x_i^\top$. For now, assume full column [rank](https://en.wikipedia.org/wiki/Rank_%28linear_algebra%29): $\operatorname{rank}(\mathbf X)=m+1$;
- $\epsilon \in \mathbb{R}^n$ – is an $n \times 1$ random column-vector, referred to as *error* or *noise*;
- $\mathbf y \in \mathbb{R}^n$ – is an $n \times 1$ column-vector - the dependent (or *target*) variable.

We can also write this expression out for each observation

$$y_i = \sum_{j=0}^m w_j X_{ij} + \epsilon_i$$

For the [Gauss–Markov theorem](https://en.wikipedia.org/wiki/Gauss%E2%80%93Markov_theorem), we treat $\mathbf X$ as fixed. If the features are random, read the following expectations, variances and covariances conditionally on $\mathbf X$. We assume:

- expectation of all random errors is zero:  $\forall i: \mathbb{E}\left[\epsilon_i\right] = 0$;
- all random errors have the same finite variance, this property is called <a href="https://en.wikipedia.org/wiki/Homoscedasticity">homoscedasticity</a>:  $\forall i: \text{Var}\left(\epsilon_i\right) = \sigma^2 < \infty$;
- random errors are uncorrelated:  $\forall i \neq j: \text{Cov}\left(\epsilon_i, \epsilon_j\right) = 0$.

An [estimator](https://en.wikipedia.org/wiki/Estimator) $\widehat w_i$ of the weight $w_i$ is called *linear* in the observed responses if

$$\widehat{w}_i = \omega_{1i}y_1 + \omega_{2i}y_2 + \cdots + \omega_{ni}y_n,$$

where the coefficients $\omega_{ki}$ may depend on $\mathbf X$ but not on $\mathbf y$ or the unknown weights. This is a separate notion from the name *linear regression*: the model is linear in its parameters. As we'll see, OLS also gives an estimator linear in the responses.

**Disclaimer:** at this point, it's time to say that we don't plan to squeeze a whole statistics course into one article, so we try to provide the general idea of the math behind OLS.

Let's introduce one more definition. Estimator $\widehat{w}_i$ is called *unbiased* when its expectation is equal to the real but unknown value of the estimated parameter:

$$\mathbb{E}\left[\widehat{w}_i\right] = w_i$$

One way to estimate the weights is ordinary least squares (OLS), which minimizes the mean squared error between observed and predicted responses. We use **half** the mean squared error to simplify differentiation; the factor $1/2$ doesn't change the minimizer:

$$\begin{array}{rcl}\mathcal{L}\left(\mathbf X, \mathbf{y}, \mathbf{w} \right) &=& \frac{1}{2n} \sum_{i=1}^n \left(y_i - \mathbf{w}^\top \mathbf{x}_i\right)^2 \\
&=& \frac{1}{2n} \left\| \mathbf{y} - \mathbf X \mathbf{w} \right\|_2^2 \\
&=& \frac{1}{2n} \left(\mathbf{y} - \mathbf X \mathbf{w}\right)^\top \left(\mathbf{y} - \mathbf X \mathbf{w}\right)
\end{array}$$

To solve this optimization problem, we need to calculate derivatives with respect to the model parameters. We set them to zero and solve the resulting equation for $\mathbf w$ (matrix differentiation may seem difficult; try to do it in terms of sums to be sure of the answer).


<details>
<summary>Small cheat sheet on matrix derivatives (click to expand)</summary>

For column vectors $\mathbf u,\mathbf v,\mathbf a$ and a square matrix $\mathbf A$ of compatible size, the following are gradients of scalar functions. The gradient with respect to a matrix has the same shape as that matrix.

$$
\begin{aligned}
\nabla_{\mathbf u}(\mathbf u^\top\mathbf a) &= \mathbf a, \\
\nabla_{\mathbf u}(\mathbf u^\top\mathbf A\mathbf u) &= (\mathbf A+\mathbf A^\top)\mathbf u, \\
\nabla_{\mathbf A}(\mathbf u^\top\mathbf A\mathbf v) &= \mathbf u\mathbf v^\top.
\end{aligned}
$$

For an invertible matrix $\mathbf A(t)$ depending differentiably on a scalar $t$,

$$\frac{d\mathbf A^{-1}}{dt}=-\mathbf A^{-1}\frac{d\mathbf A}{dt}\mathbf A^{-1}.$$

</details>


What we get is:

$$\begin{array}{rcl} \frac{\partial \mathcal{L}}{\partial \mathbf{w}} &=& \frac{\partial}{\partial \mathbf{w}} \frac{1}{2n} \left( \mathbf{y}^\top \mathbf{y} -2\mathbf{y}^\top \mathbf{X} \mathbf{w} + \mathbf{w}^\top \mathbf{X}^\top \mathbf{X} \mathbf{w}\right) \\
&=& \frac{1}{2n} \left(-2 \mathbf{X}^\top \mathbf{y} + 2\mathbf{X}^\top \mathbf{X} \mathbf{w}\right)
\end{array}$$

$$\begin{array}{rcl} \frac{\partial \mathcal{L}}{\partial \mathbf{w}} = 0 &\Leftrightarrow& \frac{1}{2n} \left(-2 \mathbf{X}^\top \mathbf{y} + 2\mathbf{X}^\top \mathbf{X} \mathbf{w}\right) = 0 \\
&\Leftrightarrow& -\mathbf{X}^\top \mathbf{y} + \mathbf{X}^\top \mathbf{X} \mathbf{w} = 0 \\
&\Leftrightarrow& \mathbf{X}^\top \mathbf{X} \mathbf{w} = \mathbf{X}^\top \mathbf{y} \\
&\Leftrightarrow& \mathbf w = (\mathbf X^\top\mathbf X)^{-1}\mathbf X^\top\mathbf y = \widehat{\mathbf w}_{\mathrm{OLS}}
\end{array}$$

Full column rank makes $\mathbf X^\top\mathbf X$ positive definite, so the stationary point is the unique minimum. Under the assumptions above, the [Gauss–Markov theorem](https://en.wikipedia.org/wiki/Gauss%E2%80%93Markov_theorem) says that the OLS estimators have the lowest variance among all linear unbiased estimators of the same coefficients.

## 2. Maximum Likelihood Estimation

One could ask why we minimize the mean squared error instead of, say, the mean absolute residual. Changing the loss doesn't change the assumptions on the errors. Instead, it changes the estimator: least absolute deviations generally isn't linear in the responses, so the Gauss–Markov comparison doesn't apply. Maximum likelihood gives us another way to understand the choice of loss.

Before we continue, let's digress to illustrate maximum likelihood estimation with a simple example.

Many people probably remember the formula of ethyl alcohol, so I decided to do an experiment to determine whether people remember a simpler formula for methanol: $\mathrm{CH_3OH}$. We surveyed 400 people to find that only 117 people remembered the formula. For another respondent drawn from the same population, a natural estimate of the probability of knowing the formula is $\frac{117}{400} \approx 29\%$. Let's show that this intuitive assessment is not only good but also a maximum likelihood estimate. Where does this estimate come from? Recall the definition of the Bernoulli distribution: a random variable has a <a href="https://en.wikipedia.org/wiki/Bernoulli_distribution">Bernoulli distribution</a> if it takes only two values ($1$ and $0$ with probability $\theta$ and $1 - \theta$, respectively) and has the following probability mass function:

$$p(x;\theta)=\theta^x(1-\theta)^{1-x},\qquad x\in\{0,1\}.$$

Here $\theta$ is the unknown probability that a respondent knows the formula. Assume the 400 responses are independent with the same success probability. For the observed sequence $\mathbf x=(x_1,\ldots,x_{400})$, with 117 successes and 283 failures, the likelihood is

$$p(\mathbf{x}; \theta) = \prod_{i=1}^{400} \theta^{x_i} \left(1 - \theta\right)^{\left(1 - x_i\right)} = \theta^{117} \left(1 - \theta\right)^{283}$$

If we recorded only the count of successes, the binomial likelihood would include the factor $\binom{400}{117}$. This factor is independent of $\theta$, so either calculation gives the same maximizer. Taking the natural logarithm preserves the maximizer and turns products into sums:

$$\log p(\mathbf x;\theta)=\log\!\left[\theta^{117}(1-\theta)^{283}\right]=117\log\theta+283\log(1-\theta).$$

Now, we want to find such a value of $\theta$ that will maximize the likelihood. For this purpose, we'll take the derivative with respect to $\theta$, set it to zero, and solve the resulting equation:

$$\frac{\partial \log p(\mathbf{x}; \theta)}{\partial \theta} = \frac{\partial}{\partial \theta} \left(117 \log \theta + 283 \log \left(1 - \theta\right)\right) = \frac{117}{\theta} - \frac{283}{1 - \theta};$$

$$\frac{117}{\theta}-\frac{283}{1-\theta}=0\quad\Longrightarrow\quad \widehat\theta=\frac{117}{400}=0.2925.$$

The second derivative is $-117/\theta^2-283/(1-\theta)^2<0$ for $0<\theta<1$, confirming a maximum.

It turns out that our intuitive assessment is exactly the maximum likelihood estimate. Now let us apply the same reasoning to the linear regression problem and try to find out what lies beyond the mean squared error. To do this, we'll need to look at linear regression from a probabilistic perspective. Our model naturally remains the same:

$$\mathbf y = \mathbf X \mathbf w + \epsilon,$$

but let's now assume that, given $\mathbf X$, the errors are **independent** and follow a centered [normal distribution](https://en.wikipedia.org/wiki/Normal_distribution) with common variance $\sigma^2>0$. These assumptions go beyond Gauss–Markov: uncorrelated errors alone need not be independent.

$$\epsilon_i\mid\mathbf X\sim\mathcal N(0,\sigma^2).$$

Let's rewrite the model from this perspective, remembering that $X_{i0}=1$:

$$
\begin{aligned}
y_i &= \sum_{j=0}^m w_j X_{ij} + \epsilon_i = \mathbf w^\top\mathbf x_i+\epsilon_i, \\
y_i\mid\mathbf X &\sim \mathcal N(\mathbf w^\top\mathbf x_i,\sigma^2).
\end{aligned}
$$

By conditional independence, the full likelihood is a product of the individual densities evaluated at the observed responses. Taking its logarithm gives

$$
\begin{aligned}
\log p(\mathbf y\mid\mathbf X;\mathbf w,\sigma^2)
&=\log\prod_{i=1}^n p(y_i\mid\mathbf x_i;\mathbf w,\sigma^2)\\
&=\sum_{i=1}^n\log\left[\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(y_i-\mathbf w^\top\mathbf x_i)^2}{2\sigma^2}\right)\right]\\
&=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_{i=1}^n(y_i-\mathbf w^\top\mathbf x_i)^2.
\end{aligned}
$$

We want to find the maximum likelihood estimate of $\mathbf w$. For any fixed $\sigma^2>0$, the first term is constant in $\mathbf w$. We can drop it and then turn maximization into minimization by changing the sign:

$$
\begin{aligned}
\widehat{\mathbf w}_{\mathrm{ML}}
&=\arg\max_{\mathbf w} p(\mathbf y\mid\mathbf X;\mathbf w,\sigma^2)\\
&=\arg\max_{\mathbf w}\log p(\mathbf y\mid\mathbf X;\mathbf w,\sigma^2)\\
&=\arg\max_{\mathbf w}\left[-\frac{1}{2\sigma^2}\sum_{i=1}^n(y_i-\mathbf w^\top\mathbf x_i)^2\right]\\
&=\arg\min_{\mathbf w}\mathcal L(\mathbf X,\mathbf y,\mathbf w).
\end{aligned}
$$

Thus, independent Gaussian errors with common variance lead us directly to squared error via maximum likelihood. We can still use OLS without normality. For comparison, independent Laplace errors centered at zero with a common scale lead to absolute error instead.


## 3. Bias-Variance Decomposition

Let's talk about the prediction error of linear regression. The same decomposition works for other predictors under squared loss. Fix a feature vector $\mathbf x$ and consider a **new** response at that point:

- The target is $y=f(\mathbf x)+\epsilon$, where $f(\mathbf x)$ is the unknown conditional mean.
- At this point the noise has mean zero and variance $\sigma^2$. In the Gaussian model above, $y\mid\mathbf x\sim\mathcal N(f(\mathbf x),\sigma^2)$, but normality isn't needed for the decomposition.
- We estimate $f(\mathbf x)$ by $\widehat f(\mathbf x)$, a linear function of the features in our regression example. Its value varies across training sets. Assume it has finite variance and the new noise is independent of the training data and any randomness in fitting the model.

The expected squared prediction error at $\mathbf x$, averaging over training sets, fitting randomness and the new response, decomposes as follows:

$$\begin{array}{rcl}
\text{Err}\left(\mathbf{x}\right) &=& \mathbb{E}\left[\left(y - \widehat{f}\left(\mathbf{x}\right)\right)^2\right] \\
&=& \mathbb{E}\left[y^2\right] + \mathbb{E}\left[\left(\widehat{f}\left(\mathbf{x}\right)\right)^2\right] - 2\mathbb{E}\left[y\widehat{f}\left(\mathbf{x}\right)\right] \\
&=& \mathbb{E}\left[y^2\right] + \mathbb{E}\left[\widehat{f}^2\right] - 2\mathbb{E}\left[y\widehat{f}\right] \\
\end{array}$$

For clarity, we will omit the notation of the argument of the functions. Let's consider each member separately. The first two are easily decomposed according to the formula $\text{Var}\left(z\right) = \mathbb{E}\left[z^2\right] - \mathbb{E}\left[z\right]^2$:

$$\begin{array}{rcl}
\mathbb{E}\left[y^2\right] &=& \text{Var}\left(y\right) + \mathbb{E}\left[y\right]^2 = \sigma^2 + f^2\\
\mathbb{E}\left[\widehat{f}^2\right] &=& \text{Var}\left(\widehat{f}\right) + \mathbb{E}\left[\widehat{f}\right]^2 \\
\end{array}$$

Note that:

$$\begin{array}{rcl}
\text{Var}\left(y\right) &=& \mathbb{E}\left[\left(y - \mathbb{E}\left[y\right]\right)^2\right] \\
&=& \mathbb{E}\left[\left(y - f\right)^2\right] \\
&=& \mathbb{E}\left[\left(f + \epsilon - f\right)^2\right] \\
&=& \mathbb{E}\left[\epsilon^2\right] = \sigma^2
\end{array}$$

$$\mathbb{E}[y] = \mathbb{E}[f + \epsilon] = \mathbb{E}[f] + \mathbb{E}[\epsilon] = f$$

And finally, we get to the last term in the sum. At fixed $\mathbf x$, the new noise $\epsilon$ is independent of the fitted prediction $\widehat f$, **not** of the response $y=f+\epsilon$ that contains it:

$$\begin{array}{rcl}
\mathbb{E}\left[y\widehat{f}\right] &=& \mathbb{E}\left[\left(f + \epsilon\right)\widehat{f}\right] \\
&=& \mathbb{E}\left[f\widehat{f}\right] + \mathbb{E}\left[\epsilon\widehat{f}\right] \\
&=& f\mathbb{E}\left[\widehat{f}\right] + \mathbb{E}\left[\epsilon\right] \mathbb{E}\left[\widehat{f}\right]  = f\mathbb{E}\left[\widehat{f}\right]
\end{array}$$

Finally, let's bring this all together:

$$\begin{array}{rcl}
\text{Err}\left(\mathbf{x}\right) &=& \mathbb{E}\left[\left(y - \widehat{f}\left(\mathbf{x}\right)\right)^2\right] \\
&=& \sigma^2 + f^2 + \text{Var}\left(\widehat{f}\right) + \mathbb{E}\left[\widehat{f}\right]^2 - 2f\mathbb{E}\left[\widehat{f}\right] \\
&=& \left(f - \mathbb{E}\left[\widehat{f}\right]\right)^2 + \text{Var}\left(\widehat{f}\right) + \sigma^2 \\
&=& \text{Bias}\left(\widehat{f}\right)^2 + \text{Var}\left(\widehat{f}\right) + \sigma^2
\end{array}$$

With that, we have reached our goal. At a fixed point the expected squared prediction error has three components:

- squared bias, $(\mathbb E[\widehat f]-f)^2$: how far the average prediction is from the true mean, squared;
- variance, $\operatorname{Var}(\widehat f)$: how much predictions vary around their average when we retrain the model;
- irreducible error, $\sigma^2$: the variance of the new response even if we knew $f$ exactly.

While we cannot do anything with the $\sigma^2$ term, we can influence the first two. Ideally, we'd like to eliminate both of these terms (upper left square of the picture), but, in practice, it is often necessary to balance between the biased and unstable estimates (high variance).

```{figure} /_static/img/topic4_bias_variance.png
:width: 480px
```

As the model becomes more flexible (e.g. when the number of free parameters grows), variance often increases while bias decreases. This is a common pattern, not a universal law. If the model memorizes noise in the training set, small changes in the data can lead to very different predictions (overfitting). On the other side, if the model is too weak, it will not be able to learn the pattern, resulting in learning something different that is offset with respect to the right solution.

```{figure} /_static/img/topic4_bias_variance2.png
:width: 480px
```

How does this relate to Gauss–Markov? In the correctly specified linear model with the assumptions of Section 1, $\widehat f(\mathbf x)=\mathbf x^\top\widehat{\mathbf w}_{\mathrm{OLS}}$ has the smallest variance among estimators of $\mathbf x^\top\mathbf w$ that are unbiased and linear in the training responses. This doesn't rule out a **biased** estimator with lower mean squared error.

## 4. Regularization of Linear Regression

There are situations where we might intentionally increase bias for the sake of stability, i.e. to reduce $\operatorname{Var}(\widehat f)$. Recall why we assumed full column rank. If the columns of $\mathbf X$ are linearly dependent, $\mathbf X^\top\mathbf X$ is singular. The inverse in our OLS formula does not exist. Least-squares solutions **still exist**, but the coefficients are not unique. All minimizing coefficient vectors give the same fitted values on the training data, since these are the orthogonal projection of $\mathbf y$ onto the column space of $\mathbf X$. This lack of uniqueness makes coefficient estimation an [ill-posed problem](https://en.wikipedia.org/wiki/Well-posed_problem).

Often we encounter multicollinearity: columns of $\mathbf X$ are *almost* linearly dependent. For example, when predicting house prices, “area with balcony” and “area without balcony” may be very strongly correlated. Even when $\mathbf X^\top\mathbf X$ is invertible, some eigenvalues $\lambda_i$ may be close to zero. The corresponding eigenvalues of $(\mathbf X^\top\mathbf X)^{-1}$ are $1/\lambda_i$, which can be very large. Small changes to the data can then lead to large changes in the estimated weights.

One way to stabilize the solution is [Tikhonov regularization](https://en.wikipedia.org/wiki/Tikhonov_regularization). We add a penalty to the squared error, using a common scaling factor for both terms:

$$\mathcal L_{\Gamma}(\mathbf w)=\frac{1}{2n}\left(\|\mathbf y-\mathbf X\mathbf w\|_2^2+\|\Gamma\mathbf w\|_2^2\right).$$

A common choice is $\Gamma=\sqrt{\lambda}\,\mathbf I$ for $\lambda>0$, where $\mathbf I$ is the identity matrix. The penalty inside the parentheses is then $\lambda\|\mathbf w\|_2^2$. Equivalently, for a corresponding choice of radius, we can minimize squared error subject to a bound on the $L_2$ norm of the weights. Differentiating the penalized objective and setting the gradient to zero gives

$$
\begin{aligned}
\nabla_{\mathbf w}\mathcal L_{\Gamma} &= \frac{1}{n}\left[\mathbf X^\top(\mathbf X\mathbf w-\mathbf y)+\lambda\mathbf w\right]=\mathbf 0,\\
(\mathbf X^\top\mathbf X+\lambda\mathbf I)\mathbf w &= \mathbf X^\top\mathbf y,\\
\widehat{\mathbf w}_{\mathrm{ridge}} &= (\mathbf X^\top\mathbf X+\lambda\mathbf I)^{-1}\mathbf X^\top\mathbf y.
\end{aligned}
$$

This is **ridge regression**. Adding $\lambda\mathbf I$ shifts each eigenvalue of $\mathbf X^\top\mathbf X$ up by $\lambda$, making the matrix invertible even when columns are redundant. For simplicity, this formula penalizes every coefficient, including $w_0$. In practice the intercept is usually left unpenalized: replace $\mathbf I$ in the normal equations by $\operatorname{diag}(0,1,\ldots,1)$, or center the features and response before fitting the slopes.

```{figure} /_static/img/topic4_ridge.png
:width: 480px
```

Ridge trades a reduction in variance for potential bias by shrinking the weights toward zero. In the figure, the OLS solution (also the Gaussian maximum likelihood or ML solution) is at the intersection of the white dotted lines. The blue points show ridge solutions for different $\lambda$. As $\lambda$ increases, the norm of the penalized weights decreases, though individual coefficients need not move monotonically. The figure calls this “MAP” because the same solution maximizes the posterior under a suitable zero-centered Gaussian prior on the weights.

```{figure} /_static/img/topic4_l2_regul.png
:width: 480px
```
## 5. Useful resources
- Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-4-linear-classification-and-regression-44a41b9b5220) based on this notebook
- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/323890/) on Habrahabr with ~ the same material. And a [lecture](https://www.youtube.com/watch?v=oTXGQ-_oqvI) on YouTube
- A nice and concise overview of linear models is given in the book ["Deep Learning"](https://www.deeplearningbook.org/) (I. Goodfellow, Y. Bengio, and A. Courville).
- Linear models are covered practically in every ML book. We recommend "Pattern Recognition and Machine Learning" (C. Bishop) and "Machine Learning: A Probabilistic Perspective" (K. Murphy).
- If you prefer a thorough overview of linear models from a statistician's viewpoint, then look at "The elements of statistical learning" (T. Hastie, R. Tibshirani, and J. Friedman).
- The book "Machine Learning in Action" (P. Harrington) will walk you through implementations of classic ML algorithms in pure Python.
- [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) library. These guys work hard on writing really clear documentation.
- Scipy 2017 [scikit-learn tutorial](https://github.com/amueller/scipy-2017-sklearn) by Alex Gramfort and Andreas Mueller.
- One more [ML course](https://github.com/diefimov/MTH594_MachineLearning) with very good materials.
- [Implementations](https://github.com/rushter/MLAlgorithms) of many ML algorithms. Search for linear regression and logistic regression.
