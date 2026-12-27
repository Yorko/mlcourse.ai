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

(assignment01_solution)=

# Assignment #1 (demo). Exploratory data analysis with Pandas. Solution

```{figure} /_static/img/ods_stickers.jpg
:name: ods_stickers
```

<p style="text-align: center;"><strong><a href="https://mlcourse.ai">mlcourse.ai</a> – Open Machine Learning Course</strong></p>

Author: [Yury Kashnitsky](https://www.linkedin.com/in/kashnitskiy/). Translated and edited by [Sergey Isaev](https://www.linkedin.com/in/isvforall/), [Artem Trunov](https://www.linkedin.com/in/datamove/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). All content is distributed under the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.


**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a1-demo-pandas-and-uci-adult-dataset) + [solution](https://www.kaggle.com/code/kashnitsky/a1-demo-pandas-and-uci-adult-dataset-solution).**

**In this task you should use Pandas to answer a few questions about the [Adult](https://archive.ics.uci.edu/dataset/2/adult) dataset. (You don't have to download the data – it's already in the repository). Choose the answers in the [web-form](https://docs.google.com/forms/d/1uY7MpI2trKx6FLWZte0uVh3ULV4Cm_tDud0VDFGCOKg).**

Unique values of features (for more information please see the link above):
- `age`: continuous;
- `workclass`: `Private`, `Self-emp-not-inc`, `Self-emp-inc`, `Federal-gov`, `Local-gov`, `State-gov`, `Without-pay`, `Never-worked`;
- `fnlwgt`: continuous;
- `education`: `Bachelors`, `Some-college`, `11th`, `HS-grad`, `Prof-school`, `Assoc-acdm`, `Assoc-voc`, `9th`, `7th-8th`, `12th`, `Masters`, `1st-4th`, `10th`, `Doctorate`, `5th-6th`, `Preschool`;
- `education-num`: continuous;
- `marital-status`: `Married-civ-spouse`, `Divorced`, `Never-married`, `Separated`, `Widowed`, `Married-spouse-absent`, `Married-AF-spouse`;
- `occupation`: `Tech-support`, `Craft-repair`, `Other-service`, `Sales`, `Exec-managerial`, `Prof-specialty`, `Handlers-cleaners`, `Machine-op-inspct`, `Adm-clerical`, `Farming-fishing`, `Transport-moving`, `Priv-house-serv`, `Protective-serv`, `Armed-Forces`;
- `relationship`: `Wife`, `Own-child`, `Husband`, `Not-in-family`, `Other-relative`, `Unmarried`;
- `race`: `White`, `Asian-Pac-Islander`, `Amer-Indian-Eskimo`, `Other`, `Black`;
- `sex`: `Female`, `Male`;
- `capital-gain`: continuous;
- `capital-loss`: continuous;
- `hours-per-week`: continuous;
- `native-country`: `United-States`, `Cambodia`, `England`, `Puerto-Rico`, `Canada`, `Germany`, `Outlying-US(Guam-USVI-etc)`, `India`, `Japan`, `Greece`, `South`, `China`, `Cuba`, `Iran`, `Honduras`, `Philippines`, `Italy`, `Poland`, `Jamaica`, `Vietnam`, `Mexico`, `Portugal`, `Ireland`, `France`, `Dominican-Republic`, `Laos`, `Ecuador`, `Taiwan`, `Haiti`, `Columbia`, `Hungary`, `Guatemala`, `Nicaragua`, `Scotland`, `Thailand`, `Yugoslavia`, `El-Salvador`, `Trinadad&Tobago`, `Peru`, `Hong`, `Holand-Netherlands`;
- `salary`: `>50K`, `<=50K`.

*Note:* In `adult.data.csv`, missing values in `workclass` (1,836 rows), `occupation` (1,843 rows), and `native-country` (583 rows) are encoded as `"?"`. Country spellings such as `Columbia`, `Holand-Netherlands`, and `Trinadad&Tobago` come directly from the original UCI dataset.


```{code-cell} ipython3
import pandas as pd

pd.set_option("display.max.columns", 100)
```


```{code-cell} ipython3
# for Jupyter-book, we copy data from GitHub; locally, to save Internet traffic,
# you can specify the data/ folder from the root of your cloned
# https://github.com/Yorko/mlcourse.ai repo
DATA_URL = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
data = pd.read_csv(DATA_URL + "adult.data.csv")
data.head()
```

**1. How many men and women (*sex* feature) are represented in this dataset?**


```{code-cell} ipython3
data["sex"].value_counts()
```

**2. What is the average age (*age* feature) of women?**


```{code-cell} ipython3
data[data["sex"] == "Female"]["age"].mean()
```

**3. What is the percentage of German citizens (*native-country* feature)?**


```{code-cell} ipython3
german_share = (data["native-country"] == "Germany").mean()
print(f"Proportion: {german_share:.6f} ({german_share * 100:.2f}%)")
```

**4-5. What are the mean and standard deviation of age for those who earn more than 50K per year (*salary* feature) and those who earn 50K or less per year?**


```{code-cell} ipython3
ages1 = data[data["salary"] == ">50K"]["age"]
ages2 = data[data["salary"] == "<=50K"]["age"]
print(
    f"The average age of the >50K group: {round(ages1.mean())} +- {ages1.std():.1f} years; "
    f"<=50K group: {round(ages2.mean())} +- {ages2.std():.1f} years."
)
```

**6. Is it true that people who earn more than 50K all have at least higher education? (*education* feature: `Bachelors`, `Prof-school`, `Assoc-acdm`, `Assoc-voc`, `Masters`, or `Doctorate`)**


```{code-cell} ipython3
data[data["salary"] == ">50K"]["education"].unique()  # No (57.8% hold one of these degrees, not 100%)
```

**7. Display age statistics for each race (*race* feature) and each gender (*sex* feature). Use *groupby()* and *describe()*. Find the maximum age of men of `Amer-Indian-Eskimo` race.**


```{code-cell} ipython3
age_stats = data.groupby(["race", "sex"])["age"].describe()
age_stats
```

```{code-cell} ipython3
max_age = age_stats.loc[("Amer-Indian-Eskimo", "Male"), "max"]
print(f"Maximum age of Amer-Indian-Eskimo men: {max_age:.0f}")
```

**8. Which group has a higher proportion of high earners (`>50K`): married men or single men (*marital-status* feature)? Consider as married those who have a *marital-status* starting with *Married* (`Married-civ-spouse`, `Married-spouse-absent` or `Married-AF-spouse`), the rest are considered single.**


```{code-cell} ipython3
# married men
data[
    (data["sex"] == "Male") & (data["marital-status"].str.startswith("Married"))
]["salary"].value_counts(normalize=True)
```

```{code-cell} ipython3
# single men
data[
    (data["sex"] == "Male") & ~(data["marital-status"].str.startswith("Married"))
]["salary"].value_counts(normalize=True)
```

It's good to be married :) *(Jokes aside, correlation does not imply causation: age is a classic confounder here — married men in this dataset average 43.7 years old compared to 32.5 for single men.)*

**9. What is the maximum number of hours a person works per week (*hours-per-week* feature)? How many people work such a number of hours, and what is the percentage of those who earn a lot (`>50K`) among them?**


```{code-cell} ipython3
max_load = data["hours-per-week"].max()
print(f"Max time - {max_load} hours/week.")

num_workaholics = data[data["hours-per-week"] == max_load].shape[0]
print(f"Total number of such hard workers: {num_workaholics}")

high_earner_share = (
    data[(data["hours-per-week"] == max_load) & (data["salary"] == ">50K")].shape[0]
    / num_workaholics
)
print(
    f"Percentage earning >50K among them: {round(100 * high_earner_share)}% "
    f"({high_earner_share:.1%})"
)
```

**10. Calculate the average working time (*hours-per-week*) for those who earn a little and a lot (*salary*) for each country (*native-country*). What will these be for Japan?**

Simple method:


```{code-cell} ipython3
for (country, salary), sub_df in data.groupby(["native-country", "salary"]):
    print(country, salary, round(sub_df["hours-per-week"].mean(), 2))
```

Elegant method:


```{code-cell} ipython3
hours_by_country = pd.crosstab(
    data["native-country"],
    data["salary"],
    values=data["hours-per-week"],
    aggfunc="mean",
).T
hours_by_country
```

```{code-cell} ipython3
# Values for Japan (note also '?' represents missing native-country values,
# and 'Holand-Netherlands' has NaN for >50K because it has only 1 record)
hours_by_country["Japan"].round(2)
```

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 1
:class: tip

Cracked the UCI Adult demo? Put your Pandas skills to the test on 120 years of Olympic Games history in [Bonus Assignment 1](bonus01) (full assignment + reference solution included in the Bonus Assignments pack).
```
