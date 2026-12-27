(topic08_intro)=

# Topic 8. Vowpal Wabbit: Learning with Gigabytes of Data

```{figure} /_static/img/topic8-teaser.png
:name: topic8-teaser
:width: 200px
:alt: The Vowpal Wabbit rabbit
```

How can we train a model when the data won't fit in memory? We'll use stochastic gradient descent (SGD) to update a model one example at a time, and feature hashing to represent millions of possible features in a fixed amount of space. Then we'll use Vowpal Wabbit to classify newsgroup posts and movie reviews. The accompanying Kaggle Notebook also covers tagging Stack Overflow questions.

## Steps in this block

1. Read the {ref}`article <topic08>` (also available as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/topic-8-online-learning-and-vowpal-wabbit)).
2. Watch the {ref}`two-part video lecture <videolecture08>` on stochastic gradient descent and Vowpal Wabbit.
3. Implement an SGD regressor from scratch in {ref}`demo assignment 8 <assignment08>` (also available as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a8-demo-implementing-online-regressor)).
4. Compare your implementation with the {ref}`solution <assignment08_solution>` (also available on [Kaggle](https://www.kaggle.com/code/kashnitsky/a8-demo-implementing-online-regressor-solution)).
5. Optional: derive the update equations and implement both a regressor and a classifier in {ref}`Bonus Assignment 8 <bonus08>`, available through the [Bonus Assignments tier](https://www.patreon.com/cw/ods_mlcourse).
