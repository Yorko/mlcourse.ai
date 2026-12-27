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

(topic10)=

# Topic 10. Gradient Boosting

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: [Alexey Natekin](https://www.linkedin.com/in/natekin/), OpenDataScience founder, Machine Learning Evangelist. Translated and edited by [Olga Daykhovskaya](https://www.linkedin.com/in/odaykhovskaya/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

<img src="https://habrastorage.org/web/4a9/edb/082/4a9edb082408442ea47a12b75f19d122.jpg" style="float: right; width: 40%" alt="" />

Today we're going to look at one of the most popular and practical machine learning algorithms: gradient boosting.

## Article outline

We recommend going through the article in order, but feel free to jump between sections.

```{contents}
```

## 1. Introduction and history of boosting

Gradient boosting is a favorite tool of many data scientists, especially for problems involving tabular data. XGBoost is so popular in [machine learning competitions](https://arxiv.org/abs/1603.02754) that the idea of stacking XGBoost models has become a meme. Boosting also plays a role in [learning to rank](https://en.wikipedia.org/wiki/Learning_to_rank#Practical_usage_by_search_engines), for example in search engines and recommender systems.

Boosting grew out of a question: **can we combine many weak models into one strong model?** Here, *weak* describes performance, not model complexity. For binary classification, the idea is that the learner can do at least a little better than random guessing under each distribution of examples it encounters.

Robert Schapire gave a positive mathematical answer in [The Strength of Weak Learnability](https://www.schapire.net/papers/strengthofweak.pdf). It took a few more years to develop practical algorithms such as AdaBoost. AdaBoost builds a weighted vote one classifier at a time. Each classifier sees the training examples with new weights that put more emphasis on examples the previous classifier got wrong.

### More about AdaBoost

Let's look at a toy classification problem. At each iteration we'll fit a decision tree of depth one, also known as a *stump*. Here are the first two iterations:

<img src="https://habrastorage.org/web/d28/78f/7ba/d2878f7bad0340fc8002e5ba6d0879a5.jpg" style="width: 70%" alt="Decision stumps fitted to successively reweighted observations" />

The size of each point represents its weight. Misclassified points gain weight relative to correctly classified points. No single stump can solve this problem, but a weighted vote of several stumps can:

<img src="https://habrastorage.org/web/b2b/029/d89/b2b029d898f64bbbb158e15d29595969.png" style="width: 70%" alt="Combined decision boundary from a weighted vote of stumps" />

Here is the pseudocode for binary AdaBoost, with labels and base predictions in $\{-1,1\}$:

1. Initialize the weights of the $n$ observations: $w_i^{(0)} = 1/n$.
2. For each round $t = 1, \dots, T$:
   - Train a classifier $b_t$ using the current weights. Calculate its **weighted** training error $\epsilon_t = \sum_{i=1}^n w_i^{(t-1)}\mathbf{1}\{y_i \ne b_t(x_i)\}$.
   - If $\epsilon_t=0$, return $b_t$ directly: it correctly classifies every training point with positive weight. If $\epsilon_t\geq 1/2$, try another weak learner or stop without adding it.
   - Otherwise set $\alpha_t = \tfrac12\ln((1-\epsilon_t)/\epsilon_t)$.
   - Update the weights: $u_i = w_i^{(t-1)}\exp(-\alpha_t y_i b_t(x_i))$.
   - Normalize: $w_i^{(t)} = u_i / \sum_{j=1}^n u_j$.
3. Predict by the sign of the score $\sum_t \alpha_t b_t(x)$ over the accepted rounds.

In [this example](https://www.youtube.com/watch?v=k4G2VCuOMMg), watch how the weights change near the boundary between the classes.

AdaBoost's success prompted [questions about why it works](https://www.cs.princeton.edu/courses/archive/spring07/cos424/papers/boosting-survey.pdf). In particular, why doesn't it always overfit as we add more classifiers? Overfitting is possible: an example with an incorrect label can receive more and more weight, distracting the learner from the rest of the data.

In 1999, Jerome Friedman proposed a general approach to boosting as optimization in function space, published in 2001 as *Greedy Function Approximation: A Gradient Boosting Machine*. This perspective also helps explain AdaBoost: its reweighting rule arises from fitting an additive model with exponential loss.

For more on the history of statistical learning, see [Friedman's interview](https://www.youtube.com/watch?v=8hupHmBVvb0) on the development of classification and regression trees (CART) and [Trevor Hastie's retrospective](https://www.youtube.com/watch?v=zBk3PK3g-Fc) on data analysis. Another example of work from Stanford's statistics department is [glinternet](https://arxiv.org/abs/1308.2719), a method for learning interactions.

We still build an ensemble one model at a time. What changes in a gradient boosting machine (GBM) is how we decide what the next model should learn: we fit it to the **negative gradient of the loss** with respect to the current predictions. This lets us apply the same idea to many different objectives.

<img src="https://habrastorage.org/webt/h2/v4/k9/h2v4k9r-4yn4jwvwz99fbss4ghi.png" alt="" />

### History of GBM

Boosting methods have been developed for generalized linear and additive models (GLMboost and GAMboost), survival analysis (CoxBoost), and ranking (RankBoost and LambdaMART). You'll encounter several names for tree-based boosting, including gradient boosted decision trees (GBDT), gradient boosted regression trees (GBRT), and multiple additive regression trees (MART). Stochastic gradient boosting trains each successive model on a sample of the training data.

Search engines such as Yahoo, Yandex, and Bing helped popularize boosting in industry. To rank search results, for example, we can penalize a model for putting a less relevant document ahead of a more relevant one.

<img src="https://habrastorage.org/web/48a/ea4/fff/48aea4fffdbe4e5f9205ba81110e6061.jpg" style="float: right; width: 30%" alt="" />

Machine learning competitions, especially on Kaggle, gave researchers and practitioners a common platform to compare algorithms on real data. The [XGBoost](https://github.com/dmlc/xgboost) library quickly gained popularity. It's based on gradient boosting, with improvements such as a regularized objective, second-order loss approximations, and efficient algorithms for finding tree splits.

## 2. GBM algorithm

### ML problem statement

Let's start with a supervised learning problem. Given training pairs $\{(x_i,y_i)\}_{i=1}^n$, we want to learn a function $f$ that predicts the target $y$ from the features $x$. A loss function $L(y,f(x))$ measures how costly a prediction is.

<img src="../../_static/img/topic10_help_with_func_compressed.png" alt="Illustration of function approximation" />

Our goal is to minimize the expected loss on new observations from the same distribution:

$$
f^* \in \underset{f}{\arg\min}\; \mathbb{E}_{X,Y}[L(Y,f(X))].
$$

We don't know that distribution, so we'll work with the sum of losses on the training data. Dividing by $n$ would give the empirical mean and would not change the minimizer. For now, assume that the loss is differentiable with respect to its second argument.

One way to simplify the search is to choose a family of functions $f(x,\theta)$ with parameters $\theta \in \mathbb{R}^d$. The problem is now to find a parameter vector that minimizes

$$
J(\theta) = \sum_{i=1}^n L(y_i,f(x_i,\theta)).
$$

An analytical solution often doesn't exist. If the model is differentiable in its parameters, we can try **gradient descent**:

1. Choose starting parameters $\theta_0$, a step size $\eta>0$, and a number of iterations $M$.
2. For $t = 1,\dots,M$, calculate the gradient of the **whole training objective** at the current parameters and take a step in the opposite direction:

   $$
   \Delta\theta_t = -\eta\nabla J(\theta_{t-1}), \qquad
   \theta_t = \theta_{t-1} + \Delta\theta_t.
   $$

3. Use the fitted model $\hat f(x)=f(x,\theta_M)$, where $\theta_M = \theta_0 + \sum_{t=1}^M \Delta\theta_t$.

<img src="https://habrastorage.org/web/2b5/5d6/90d/2b55d690d99e4ec0976b360aae6ce4df.jpg" alt="" />

### Functional gradient descent

What if, instead of updating a parameter vector, we updated the function itself? Start with an initial prediction $F_0(x)$ and add a sequence of corrections, each a function of $x$:

$$
F_M(x) = F_0(x) + \sum_{t=1}^M \rho_t h_t(x).
$$

Each $h_t$ belongs to a family of base learners $h(x,\theta)$, such as shallow decision trees. Their sum can be much more flexible than any single member of the family. At step $t$, keep the previous model $F_{t-1}$ fixed. Ideally, we'd choose the next learner and its coefficient together:

$$
(\rho_t,\theta_t) \in \underset{\rho,\theta}{\arg\min}\;
\sum_{i=1}^n L\big(y_i,F_{t-1}(x_i)+\rho h(x_i,\theta)\big).
$$

Solving this problem directly for every combination of loss and base learner would be difficult. Here's the key idea: on the training data, the model is represented by its $n$ predictions. We can differentiate the loss with respect to each prediction, even when we can't differentiate the base learner with respect to its parameters. This is why we can use decision trees.

The negative derivatives tell us how we'd like to change the predictions. We call these numbers **pseudo-residuals**:

$$
r_{it} = -\left.\frac{\partial L(y_i,z)}{\partial z}\right|_{z=F_{t-1}(x_i)},
\qquad i=1,\ldots,n.
$$

We only have these numbers at the training points. To get a correction we can apply to new observations, fit a regression model to them by least squares:

$$
\theta_t \in \underset{\theta}{\arg\min}\; \sum_{i=1}^n (r_{it} - h(x_i,\theta))^2,
\qquad h_t(x) = h(x,\theta_t).
$$

In practice, a greedy tree-building algorithm only approximates this minimization. Once we have a direction $h_t$, we choose how far to move along it by minimizing the **original loss**, not the squared error of the pseudo-residuals:

$$
\rho_t \in \underset{\rho}{\arg\min}\; \sum_{i=1}^n L\big(y_i,F_{t-1}(x_i) + \rho h_t(x_i)\big).
$$

This is a one-dimensional optimization problem, often called a *line search*. Notice that we fit a regression model even when the original task is classification.

<img src="../../_static/img/topic10_regression_for_everybody.jpg" style="width: 60%" alt="Regression for everybody" />

### Friedman's classic GBM algorithm

Let's put it all together. We need a training set, a number of iterations $M$, a loss function, and a family of base learners with a training procedure and hyperparameters, such as the maximum depth of a tree.

1. Start with the best constant prediction $F_0(x)=\gamma$, where $\gamma \in \arg\min_c \sum_{i=1}^n L(y_i,c)$.
2. For $t=1,\ldots,M$:
   - Compute the pseudo-residuals $r_{it}$ at the current predictions $F_{t-1}(x_i)$.
   - Fit a base learner $h_t$ to the pairs $(x_i,r_{it})$.
   - Find the coefficient $\rho_t$ by line search, or use a closed-form solution when one is available.
   - Update the model: $F_t(x)=F_{t-1}(x)+\rho_t h_t(x)$.
3. Return $\hat f(x)=F_M(x)=\gamma+\sum_{t=1}^M \rho_t h_t(x)$.
4. Conquer Kaggle and the rest of the world!

### Step-by-step example: how GBM works

Let's try to recover a cosine curve from 300 noisy observations. We take $x \in [-5,5]$ and $y=\cos(x)+\epsilon$, where $\epsilon$ is independent Gaussian noise with mean zero and **standard deviation** $1/5$.

<img src="https://habrastorage.org/web/9fe/04d/7ba/9fe04d7ba5a645d49fc6aa3e875c8c41.jpg" alt="Noisy observations around a cosine curve" />

We'll fit three regression trees of depth two, one per iteration. To minimize mean squared error, it is convenient to use **half the squared error** per observation:

$$
L(y,f)=\tfrac12(y-f)^2, \qquad -\frac{\partial L}{\partial f}=y-f.
$$

The factor of $1/2$ doesn't change the minimizer. It makes the pseudo-residuals exactly the ordinary residuals, rather than twice the residuals.

The best constant is the sample mean $\gamma = \frac{1}{n}\sum_{i=1}^n y_i$. At each step, a least-squares regression tree predicts the mean residual in each leaf. Adding this mean is already the optimal constant correction in that leaf, so we can set $\rho_t=1$ without a line search.

The blue plots show the current approximation, and the green plots show the individual trees fitted to the residuals. The numbers indicate the iterations:

<img src="https://habrastorage.org/web/edb/328/98a/edb32898ad014d8d95782759d11f63fb.png" alt="Three boosting steps: regression trees fit the residuals left by the previous approximation" />

The first shallow tree captures the branch on the left ($x \in [-5,-4]$) but misses its counterpart on the right. The next tree can focus on what the first one missed. By the second iteration, the ensemble has recovered the basic shape of the curve.

The **sum** of squared residuals falls in this example, although an individual observation's error can increase. A finite sum of trees with constant leaf values is a step function. It can approximate a smooth curve closely without reproducing it exactly. Try changing the number and depth of trees in the interactive demo on [Brilliantly Wrong](https://arogozhnikov.github.io/2016/06/24/gradient_boosting_explained.html).

<img src="https://habrastorage.org/web/779/3e0/e66/7793e0e66b7d4871b6391a94cd5d4cf2.jpg" alt="Interactive illustration of successive boosting steps" />

## 3. Loss functions

What if we want the 75th percentile instead of the mean? Or a classifier instead of a regressor? Changing the loss changes the best initial constant, the pseudo-residuals, and the line search. We can keep the same procedure for fitting the next tree.

### Regression loss functions

For a real-valued target, choose the loss according to the property of the conditional distribution of $Y$ given $X=x$ that you want to estimate:

- **Squared error** $L(y,f)=(y-f)^2$ targets the conditional mean. Large errors receive a quadratic penalty.
- **Absolute error** $L(y,f)=|y-f|$ targets a conditional median. It penalizes large errors less heavily and is less sensitive to outliers. It isn't differentiable at $y=f$, but we can choose a subgradient there.
- **Quantile loss** targets a conditional quantile at level $\alpha \in (0,1)$:

$$
L_{\alpha}(y,f)=
\begin{cases}
(1-\alpha)|y-f|, & y \leq f, \\
\alpha |y-f|, & y > f.
\end{cases}
$$

At $\alpha=0.5$ this is half the absolute error. At $\alpha=0.75$, underpredicting by one unit costs three times as much as overpredicting by one unit.

<img src="https://habrastorage.org/web/6d5/e3a/09c/6d5e3a09c703491b947fde851e412ac0.png" style="width: 60%" alt="Squared, absolute and asymmetric quantile losses" />

Let's estimate the conditional 75th percentile of the noisy cosine data. We'll keep the same 300 observations, three iterations, and depth-two regression trees. With $\alpha=0.75$, the pseudo-residuals are

$$
r_{it} =
\begin{cases}
-0.25, & y_i \leq F_{t-1}(x_i), \\
\phantom{-}0.75, & y_i > F_{t-1}(x_i).
\end{cases}
$$

At equality we've chosen one of the valid negative subgradients. Even though the pseudo-residuals take just two values, we still fit a **regression** tree. Its leaf means depend on the proportion of observations above the current estimate. We initialize with the sample 75th percentile of $y$ and use a line search for $\rho_t$.

<img src="https://habrastorage.org/web/0e6/7dd/614/0e67dd614076499e91c8c4238457ae4d.png" alt="Quantile boosting with two possible pseudo-residual values at each step" />

Why does the fitted curve look like a shifted cosine? The noise has the same distribution at every $x$. If $\Phi$ is the standard normal distribution function, the **true** conditional 75th percentile is

$$
Q_{0.75}(Y\mid X=x) = \cos(x) + 0.2\,\Phi^{-1}(0.75) \approx \cos(x)+0.135.
$$

The fitted mean and quantile curves need not differ by exactly this amount in a finite sample. Estimating the 90th percentile can be harder: near the true quantile only about 10% of observations lie above it, so a small leaf may contain very few such observations.

**A few more words on regression losses.** The [Huber loss](https://en.wikipedia.org/wiki/Huber_loss) is quadratic for small **residuals** and linear in their absolute value beyond a threshold. The transition depends on the size of each residual, not the number of outliers.

In the next example, the data come from $y=\sin(x)/x$ (with value 1 at zero) plus noise with a Gaussian component and occasional outliers. The figure compares loss functions and their fits to the noisy data.

<img src="https://habrastorage.org/web/130/05b/222/13005b222e8a4eb68c3936216c05e276.jpg" alt="Boosted spline fits for different losses on a noisy sinc curve" />

[View the original figure](https://habrastorage.org/web/130/05b/222/13005b222e8a4eb68c3936216c05e276.jpg).

Here, the base learners are splines. See, boosting doesn't always have to use trees! Compare the squared-error, absolute-error, and Huber fits near the outliers. Notice also how the 10th, 50th, and 90th percentile curves differ: they estimate different properties of the same conditional distribution.

Several libraries support robust losses. For instance, scikit-learn's `GradientBoostingRegressor` supports `loss="huber"`. XGBoost offers `reg:pseudohubererror`, a smooth approximation to Huber loss. Another alternative to quantiles is [conditional expectiles](https://www.slideshare.net/slideshow/quantile-and-expectile-regression/69699681), which use asymmetric squared errors.

### Classification loss functions

For binary classification we'll use labels $y\in\{-1,1\}$ and a real-valued score $f$. A positive margin $yf$ means a correct classification; a negative margin means a mistake. Squared loss is possible here, but two common losses that directly reward larger margins are:

- **Logistic loss** $L(y,f)=\log(1+\exp(-2yf))$. With this convention, $f$ is **half** the log odds, so the predicted probability of class $+1$ is $1/(1+\exp(-2f))$. Even a correctly classified observation has positive loss at a finite margin.
- **Exponential loss** $L(y,f)=\exp(-yf)$. Binary AdaBoost can be derived by minimizing this loss one classifier at a time. For large negative margins, exponential loss grows much faster than logistic loss.

<img src="https://habrastorage.org/web/bf5/9de/dcf/bf59dedcfd9d49b18e89ce342b09ce69.png" style="width: 60%" alt="Logistic and exponential losses as functions of the classification margin" />

Let's generate a binary target by taking the sign of the noisy cosine. We've added a little vertical jitter to the plotted labels so that overlapping observations are easier to see.

<img src="https://habrastorage.org/web/e72/513/78b/e7251378bf6d459ab1aeea7a1f1996a1.jpg" alt="Binary labels obtained from the sign of the noisy cosine" />

Again we'll use 300 observations and three depth-two regression trees. The **negative gradient** of the logistic loss gives us the pseudo-residuals

$$
r_{it}=\frac{2y_i}{1+\exp(2y_i F_{t-1}(x_i))}.
$$

How should we initialize the ensemble? Let $p$ be the fraction of positive labels, with $0<p<1$. For a constant score $\gamma$, the mean loss is

$$
p\log(1+\exp(-2\gamma)) + (1-p)\log(1+\exp(2\gamma)).
$$

Setting the derivative to zero gives $\exp(2\gamma)=p/(1-p)$. The optimal constant is therefore

$$
F_0(x)=\gamma=\tfrac12\log\frac{p}{1-p}.
$$

<img src="https://habrastorage.org/web/f8a/054/702/f8a05470271448d9bc0d4dc3e524a571.png" style="width: 60%" alt="The logistic loss for the initial score has a minimum near minus 0.27" />

About 37% of the labels are positive and 63% negative. The initial score is therefore negative, around $-0.27$, consistent with the minimum in the plot. Let's see what happens as we add trees:

<img src="https://habrastorage.org/web/7b4/ab0/5fa/7b4ab05fa0a543bfad94950e47f91568.png" alt="Three boosting steps for classification, with larger corrections for confidently misclassified observations" />

The scores become more negative in regions dominated by the negative class. Where both labels occur, the model has less reason to be confident. Notice how the pseudo-residuals shrink for confidently correct predictions but remain large for confidently wrong ones.

### Weights

Sometimes mistakes on particular observations matter more than others. For instance, we might care most about large movements in a financial time series, or about churn among customers with high lifetime value.

<img src="https://habrastorage.org/web/0c0/ad0/3a4/0c0ad03a4c4b46bfa5bcd5101678c9c4.jpg" alt="" />

One option is to design a new loss and derive its gradient (and perhaps its Hessian). A simpler alternative is to assign greater weight to the observations we care about. Class weighting is one familiar example. We can choose fixed weights $w_i=w(x_i,y_i)$, provided that $w_i \geq 0$ and $\sum_i w_i>0$.

In the version of functional gradient descent above, multiplying each observation's loss by its weight also multiplies its pseudo-residual by that weight:

$$
L_i(z) = w_i L(y_i,z), \qquad
r_{it} = -w_i\left.\frac{\partial L(y_i,z)}{\partial z}\right|_{z=F_{t-1}(x_i)}.
$$

We fit these scaled pseudo-residuals by ordinary least squares and use the weighted loss for initialization and line search. Some implementations instead fit the unscaled pseudo-residuals by weighted least squares. These are different procedures; don't apply the weights twice.

Weights that depend on the target can change what the model estimates. For example, weighting absolute error by $|y|$ does **not** give squared error. For $y\ne f$, the negative gradient is $|y|\operatorname{sign}(y-f)$: its magnitude depends on the target, not on the size of the residual.

Let's try an asymmetric weight function on our binary classification example:

$$
w(x) =
\begin{cases}
0.1, & x \leq 0, \\
0.1 + |\cos(x)|, & x > 0.
\end{cases}
$$

<img src="https://habrastorage.org/web/8c2/1b1/aa4/8c21b1aa47134f7aa46b15ef910369b2.png" alt="Weights stay low on the left and vary with the absolute cosine on the right" />

We expect the model to spend less of its limited capacity on negative values of $x$. On the right, the largest weights occur near the peaks and troughs of the cosine. We'll keep the other settings from the classification example, including the line search.

<img src="https://habrastorage.org/web/afc/cca/72a/afccca72a0774990b685de37b0fe9d9f.png" alt="Weighted pseudo-residuals and boosted scores with more detail on the right" />

Look at the first set of pseudo-residuals. Their magnitudes now reflect the shape of the weight function. By the third iteration, the model has devoted more detail to the right side of the plot than to the left.

Before designing a custom loss, consider whether weighting a simpler one would capture the costs that matter to you. Check the result on held-out data using a metric that reflects those costs.

## 4. Conclusion

Gradient boosting is a way of building an ensemble one correction at a time. The choice of loss tells us what to predict, the negative gradient tells us what the next learner should fit, and the line search determines how much of that correction to add.

Boosted trees are strong baselines for many tabular problems. Boosting has also been adapted for [reinforcement learning in Minecraft](https://arxiv.org/abs/1603.04119), and the [Viola–Jones object detector](https://en.wikipedia.org/wiki/Viola%E2%80%93Jones_object_detection_framework#Learning_algorithm) uses AdaBoost.

We deliberately kept the examples to three iterations and left regularization, subsampling, and hyperparameter tuning for later. What if we used 30 trees instead of three? Extra trees can help the model follow the signal, but they can also fit noise. The illustrations below show a good regression fit and an overfit classifier. Use validation performance, not training loss alone, to decide when to stop.

<img src="../../_static/img/topic10_good_fit.png" style="width: 60%" alt="A step function follows the trend of the noisy cosine" />
<img src="../../_static/img/topic10_overfitting.png" style="width: 60%" alt="A classifier makes sharp changes near the edges of the data" />

<img src="https://habrastorage.org/web/27f/0f5/3be/27f0f53be9424cb1afaffb9a0e32909f.jpg" alt="" />

[Experiment with the number of trees and the learning rate in this interactive demo](https://arogozhnikov.github.io/2016/07/05/gradient_boosting_playground.html).

## 5. Useful resources

- Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [playlist](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
- Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
- mlcourse.ai {ref}`video lectures on gradient boosting <videolecture10>`
- Jerome Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451)
- Alexey Natekin and Alois Knoll, [Gradient boosting machines, a tutorial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3885826/)
- Trevor Hastie, Robert Tibshirani, and Jerome Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), Chapter 10
- [Gradient boosting](https://en.wikipedia.org/wiki/Gradient_boosting) on Wikipedia
- [Introduction to boosted trees](https://xgboost.readthedocs.io/en/latest/tutorials/model.html) in the XGBoost documentation
- [Video lecture by Trevor Hastie](https://www.youtube.com/watch?v=wPqtzj5VZus) on GBM at an H2O.ai conference
- [CatBoost vs. LightGBM vs. XGBoost](https://towardsdatascience.com/catboost-vs-lightgbm-vs-xgboost-c80f40662924/) on Towards Data Science
- [Benchmarking and Optimization of Gradient Boosting Decision Tree Algorithms](https://arxiv.org/abs/1809.04559) and [XGBoost: Scalable GPU Accelerated Learning](https://arxiv.org/abs/1806.11248)
