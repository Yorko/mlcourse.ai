(bonus10)=

# Bonus Assignment 10. Gradient Boosting from Scratch

```{figure} /_static/img/topic10-teaser.jpeg
:width: 200px
```

You can purchase a Bonus Assignments pack with the best non-demo versions of [mlcourse.ai](https://mlcourse.ai/) assignments. Select the ["Bonus Assignments" tier](https://www.patreon.com/ods_mlcourse) on Patreon or a [similar tier](https://boosty.to/ods_mlcourse/purchase/1142055?ssource=DIRECT&share=subscription_link) on Boosty (rus).

<div class="row">
  <div class="col-md-8" markdown="1">
  <p align="center">
  <a href="https://www.patreon.com/ods_mlcourse">
         <img src="../../_static/img/become_a_patron.png" alt="Become a patron">
  </a>
  &nbsp;&nbsp;
  <a href="https://boosty.to/ods_mlcourse">
         <img src="../../_static/img/boosty_logo.png" width="200" alt="Boosty">
  </a>
  </p>
  </div>
  <div class="col-md-4" markdown="1">
  <details>
  <summary>Details of the deal</summary>

mlcourse.ai is still in self-paced mode but we offer you Bonus Assignments with solutions for a contribution of $17/month. The idea is that you pay for ~1-5 months while studying the course materials, but a single contribution is still fine and opens your access to the bonus pack.

mlcourse.ai is never supposed to go fully monetized (it's created in the wonderful open ODS.ai community and will remain open and free) but it'd help to cover some operational costs, and Yury also put in quite some effort into assembling all the best assignments into one pack. Please note that unlike the rest of the course content, Bonus Assignments are copyrighted. Informally, Yury's fine if you share the pack with 2-3 friends but public sharing of the Bonus Assignments pack is prohibited.
</details>
  </div>
</div><br>

In this assignment, we derive the gradients and implement gradient boosting from scratch. We'll use the same class for a binary classifier with logistic loss and two regressors, one for mean squared error (MSE) and one for root mean squared logarithmic error (RMSLE). Here is one of the questions:

<div align="center">
<img src="../../_static/img/assignment10_teaser_math.png" alt="Question 1: What is the gradient of the mean squared error with respect to the predictions?" />
</div>
<br>

**Correction to the screenshot:** The minus sign in the first line of the log loss formula applies to both terms, as in the sum on the next line. For one observation with label $y \in \{0,1\}$ and predicted probability $0 < p < 1$, the loss is $-[y\log p + (1-y)\log(1-p)]$.

Here are the residuals at successive boosting iterations and the corresponding tree predictions:

<div align="center">
<img src="../../_static/img/assignment10_teaser_residuals.png" alt="Residuals in blue and fitted trees in red; the residuals shrink over successive iterations." />
</div>
<br>
