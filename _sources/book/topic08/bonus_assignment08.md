(bonus08)=

# Bonus Assignment 8. Stochastic gradient descent for classification and regression

```{figure} /_static/img/topic8-teaser.png
:width: 200px
:alt: The Vowpal Wabbit rabbit
```

You can purchase a Bonus Assignments pack with the best non-demo versions of [mlcourse.ai](https://mlcourse.ai/) assignments. Select the ["Bonus Assignments" tier](https://www.patreon.com/cw/ods_mlcourse) on Patreon or a [similar tier](https://boosty.to/ods_mlcourse/purchase/1142055?ssource=DIRECT&share=subscription_link) on Boosty (in Russian).

<div class="row">
  <div class="col-md-8">
  <p align="center">
  <a href="https://www.patreon.com/cw/ods_mlcourse">
         <img src="../../_static/img/become_a_patron.png" alt="Become a patron">
  </a>
  &nbsp;&nbsp;
  <a href="https://boosty.to/ods_mlcourse">
         <img src="../../_static/img/boosty_logo.png" width="200" alt="Support on Boosty">
  </a>
  </p>
  </div>
  <div class="col-md-4">
  <details>
  <summary>Details of the deal</summary>

mlcourse.ai is still in self-paced mode but we offer you Bonus Assignments with solutions for a contribution of $17/month. The idea is that you pay for ~1-5 months while studying the course materials, but a single contribution is still fine and opens your access to the bonus pack.

mlcourse.ai is never supposed to go fully monetized (it's created in the wonderful open ODS.ai community and will remain open and free) but it'd help to cover some operational costs, and Yury also put in quite some effort into assembling all the best assignments into one pack. Please note that unlike the rest of the course content, Bonus Assignments are copyrighted. Informally, Yury's fine if you share the pack with 2-3 friends but public sharing of the Bonus Assignments pack is prohibited.
</details>
  </div>
</div><br>

This assignment extends the {ref}`demo assignment <assignment08>` on implementing an SGD regressor. It also explores the mathematics behind stochastic gradient descent. Here is one of the questions:

<br>
<div align="center">
<img src="../../_static/img/assignment8_teaser_update_formula.png" alt="Which SGD update minimizes the L2-regularized logistic loss?">
</div>


**A note on scaling:** The answer choices assume that $C$ multiplies the *mean* logistic loss. The screenshot shows a *sum* over $\ell$ examples instead. To express that same objective using the mean loss, use $\ell C$ in place of $C$ and leave the regularization term unchanged.

Finally, we implement an SGD regressor and an SGD classifier from scratch and validate both on real-world datasets.

<p>
  <img src="../../_static/img/assignment8_teaser_sdg_classifier.png" width="450" alt="Starter code for an SGD classifier" />
    <img src="../../_static/img/assignment8_teaser_loss.png" width="250" alt="Training log loss decreasing from about 0.69 to 0.31" />
</p>
