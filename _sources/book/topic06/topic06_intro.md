(topic06_intro)=

# Topic 6. Feature Engineering and Feature Selection

```{figure} /_static/img/topic6-teaser.png
:name: topic6-teaser
:alt: Distribution of session start times for Alice and other users
:width: 200px
```

When does Alice usually browse the web? A simple feature like the hour a session starts can help distinguish her from other users. Feature engineering is partly a craft: deciding which patterns matter takes knowledge of the problem. We'll explore how to extract features from text, images, geographic coordinates, and timestamps, then put those ideas to work on Kaggle.

## Steps in this block

1. Read the {ref}`article <topic06>` (also available as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/topic-6-feature-engineering-and-feature-selection)).
2. Try {ref}`Demo Assignment 6 <assignment06>`. Build on the “Alice” competition baselines from {ref}`Topic 4 <topic04_intro>`. Review [Correct time-aware cross-validation scheme](https://www.kaggle.com/code/kashnitsky/correct-time-aware-cross-validation-scheme) and [Model validation in a competition](https://www.kaggle.com/code/kashnitsky/model-validation-in-a-competition), then engineer new features. Aim for a public leaderboard ROC AUC of about 0.955 or higher, or improve on a stronger publicly shared solution by at least 0.5%. Please keep high-performing solutions private.
3. **Optional:** In {ref}`Bonus Assignment 6 <bonus06>`, predict the popularity of a Medium article. Start with a text-only baseline, then add other features and try a few Kaggle tricks. The assignment and solution are part of the paid Bonus Assignments pack.
