(assignment06)=

# Assignment 6 (demo). Beating baselines in a competition

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai banner" />

**[mlcourse.ai](../index.md) – Open Machine Learning Course**

Author: Yury Kashnitsky. All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

Build on the simple baselines from {ref}`Topic 4 <topic04_intro>` in the [“Alice” competition](https://www.kaggle.com/c/catch-me-if-you-can-intruder-detection-through-webpage-session-tracking2). The task is to distinguish Alice's browsing sessions from those of other users. Start with these two Kaggle Notebooks:

- [Correct time-aware cross-validation scheme](https://www.kaggle.com/code/kashnitsky/correct-time-aware-cross-validation-scheme)
- [Model validation in a competition](https://www.kaggle.com/code/kashnitsky/model-validation-in-a-competition)

Engineer new features and evaluate them on later sessions than the ones used for training. Aim for a ROC AUC of about 0.955 or higher on the [public leaderboard](https://www.kaggle.com/c/catch-me-if-you-can-intruder-detection-through-webpage-session-tracking2/leaderboard). If a stronger solution has already been shared, try to improve on the best publicly shared score by at least 0.5% instead.

**Please do not share high-performing solutions.** This keeps the competition challenging for students here and in other courses. For more guidance, see {ref}`Bonus Assignment 4 <bonus04>`.

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 6
:class: tip

Extract text, author, and time features from raw JSON files and **beat baselines in the “How good is your Medium article?” Kaggle competition** in {ref}`Bonus Assignment 6 <bonus06>`. The full assignment and reference solution are included in the Bonus Assignments pack.
```
