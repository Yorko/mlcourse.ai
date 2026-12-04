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

(topic01)=

# Exploratory data analysis with Pandas

```{figure} /_static/img/ods_stickers.jpg
:name: ods_stickers
```

<p style="text-align: center;"><strong><a href="https://mlcourse.ai">mlcourse.ai</a> – Open Machine Learning Course</strong></p>

Author: [Yury Kashnitsky](https://yorko.github.io). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Sergey Isaev](https://www.linkedin.com/in/isvforall/), and [Artem Trunov](https://www.linkedin.com/in/datamove/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


```{figure} /_static/img/topic01/pandas.jpg
:name: pandas
```
_Source: Getty Images_

## Article outline

```{contents}
```

## 1. Demonstration of the main Pandas methods

There are many excellent tutorials available on `Pandas` and visual data analysis. If you already have a good understanding of these topics, you can move on to [the third article](topic03) in the series, which focuses on machine learning.

**[Pandas](https://pandas.pydata.org)** is a powerful Python library that makes it easy to analyze data. It is especially useful for working with data stored in table formats such as `.csv`, `.tsv`, or `.xlsx`. With `Pandas`, you can easily load, process, and analyze data using SQL-like commands. When used in conjunction with `Matplotlib` and `Seaborn`, `Pandas` provides a wealth of opportunities for visualizing and analyzing tabular data.

The core data structures in Pandas are **Series** and **DataFrames**. A `Series` is a one-dimensional indexed array of a single data type, while a `DataFrame` is a two-dimensional table where each column contains data of the same type. Think of a `DataFrame` as a collection of `Series` objects. DataFrames are ideal for representing real-world data, with each row representing an instance (such as an observation) and each column representing a feature of that instance.

```{figure} /_static/img/topic01/df_and_series.png
:name: df_and_series
```


```{code-cell} ipython3
import numpy as np
import pandas as pd

pd.set_option("display.precision", 2)
pd.set_option("future.no_silent_downcasting", True)
```


We demonstrate the main methods in action by analyzing a dataset on the churn rate of telecom operator clients. Let’s read the data (using the `read_csv` method), and take a look at the first 5 lines using the `head` method:



```{code-cell} ipython3
# for Jupyter-book, we copy data from GitHub. Locally, to save Internet traffic,
# you can specify the data/ folder from the root of your cloned
# https://github.com/Yorko/mlcourse.ai repo
DATA_URL = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```


```{code-cell} ipython3
df = pd.read_csv(DATA_URL + "telecom_churn.csv")
df.head()
```

<details>
<summary>Printing DataFrames in Jupyter notebooks</summary>

In Jupyter notebooks, Pandas DataFrames are printed as these pretty tables seen above, while `print(df.head())` is less nicely formatted.
By default in Jupyter, Pandas displays 20 columns and 60 rows, so if your DataFrame is bigger, use the `set_option` function as shown in the example below:

```python
pd.set_option("display.max_columns", 100)
pd.set_option("display.max_rows", 100)
```

</details>

Recall that each row corresponds to one client, an **instance**, and columns are **features** of this instance.

Let’s have a look at data dimensionality, feature names, and feature types.


```{code-cell} ipython3
print(df.shape)
```

From the output, we can see that the table contains 3333 rows and 20 columns.

Now let’s try printing out column names using `columns`:


```{code-cell} ipython3
print(df.columns)
```

We can use the `info()` method to output some general information about the dataframe:


```{code-cell} ipython3
df.info()
```

`bool`, `int64`, `float64` and `object` are the data types of our features. We see that one feature is logical (`bool`), 3 features are of type `object`, and 16 features are numeric. With this same method, we can easily see if there are any missing values. Here, there are none because each column contains 3333 observations, the same number of rows we saw before with `shape`. *(In practice, you can also count missing values per column with `df.isna().sum()`, and handle placeholder strings like `"?"` when loading data via `pd.read_csv(..., na_values="?")` — useful to keep in mind for Assignment 1.)*

We can **change the column type** with the `astype` method. Let’s apply this method to the `Churn` feature to convert it into `int64`:



```{code-cell} ipython3
df["Churn"] = df["Churn"].astype("int64")
```


The `describe` method shows basic statistical characteristics of each numerical feature (`int64` and `float64` types): number of non-missing values, mean, standard deviation, range, median, 0.25 and 0.75 quartiles.


```{code-cell} ipython3
df.describe()
```

In order to see statistics on non-numerical features, one has to explicitly indicate data types of interest in the `include` parameter (or use `exclude="number"`). Since we just converted `Churn` to `int64`, only the three `object` columns remain below:


```{code-cell} ipython3
df.describe(include=["object", "bool"])
```

For categorical (type `object`), boolean (type `bool`), and discrete numeric features we can use the `value_counts` method. Let's take a look at the distribution of `Churn`:


```{code-cell} ipython3
df["Churn"].value_counts()
```

2850 users out of 3333 are *loyal*; their `Churn` value is 0. To calculate fractions, pass `normalize=True` to the `value_counts` function *(displayed rounded to two decimal places because of `display.precision = 2` above; the exact shares are 85.5% and 14.5%)*.


```{code-cell} ipython3
df["Churn"].value_counts(normalize=True)
```


### Sorting

A `DataFrame` can be sorted by the value of one of the variables (i.e columns). For example, we can sort by *Total day charge* (use `ascending=False` to sort in descending order):



```{code-cell} ipython3
df.sort_values(by="Total day charge", ascending=False).head()
```

We can also sort by multiple columns:


```{code-cell} ipython3
df.sort_values(by=["Churn", "Total day charge"], ascending=[True, False]).head()
```


### Indexing and retrieving data

A `DataFrame` can be indexed in a few different ways.

To get a single column, you can use a `DataFrame['Name']` construction. Let's use this to answer a question about that column alone: **what is the proportion of churned users in our dataframe?**




```{code-cell} ipython3
df["Churn"].mean()
```


14.5% is actually quite bad for a company; such a churn rate can make the company go bankrupt.

**Boolean indexing** with one column is also very convenient. The syntax is `df[P(df['Name'])]`, where `P` is some logical condition that is checked for each element of the `Name` column. The result of such indexing is the `DataFrame` consisting only of the rows that satisfy the `P` condition on the `Name` column.

Let's use it to answer the question:

**What are the average values of numerical features for churned users?**

Here we pass `numeric_only=True` to compute the mean across numerical columns only (equivalently, you can first select numeric columns with `select_dtypes(include=np.number)`).

```{code-cell} ipython3
df[df["Churn"] == 1].mean(numeric_only=True)
```

**How much time (on average) do churned users spend on the phone during daytime?**


```{code-cell} ipython3
df[df["Churn"] == 1]["Total day minutes"].mean()
```


**What is the maximum length of international calls among loyal users (`Churn == 0`) who do not have an international plan?**




```{code-cell} ipython3
df[(df["Churn"] == 0) & (df["International plan"] == "No")]["Total intl minutes"].max()
```


DataFrames can be indexed by column name (label) or row name (index) or by the serial number of a row. The `loc` indexer is used for **indexing by name (label)**, while `iloc` is used for **indexing by position (integer index)** (both use square brackets, not parentheses). Note that when combining row filtering and column selection (like the examples above), single-step indexing such as `df.loc[df["Churn"] == 1, "Total day minutes"].mean()` is generally preferred over chained indexing (`df[...][...]`).

In the first case below, we say *"give us the values of the rows with index from 0 to 5 (inclusive) and columns labeled from State to Area code (inclusive)"*. In the second case, we say *"give us the values of the first five rows in the first three columns"* (as in a typical Python slice: the maximal value is not included).



```{code-cell} ipython3
df.loc[0:5, "State":"Area code"]
```


```{code-cell} ipython3
df.iloc[0:5, 0:3]
```

If we need the first or the last line of the data frame, we can use the `df[:1]` or `df[-1:]` construction:


```{code-cell} ipython3
df[-1:]
```


### Applying Functions to Cells, Columns and Rows

**To apply functions to each column, use `apply()`:**



```{code-cell} ipython3
df.apply(np.max)
```

The `apply` method can also be used to apply a function to each row of a `DataFrame` (by passing `axis=1`), or to each element of a single `Series` (column). Lambda functions are very convenient in such scenarios. For example, if we need to select all states starting with `'W'`, we can do it like this:


```{code-cell} ipython3
df[df["State"].apply(lambda state: state[0] == "W")].head()
```

For string operations specifically, Pandas also provides faster, vectorized `.str` methods — here, `df[df["State"].str.startswith("W")].head()` returns the exact same result (and will come in handy in Assignment 1).

The `map` method can be used to **replace values in a column** by passing a dictionary of the form `{old_value: new_value}` as its argument:


```{code-cell} ipython3
d = {"No": False, "Yes": True}
df["International plan"] = df["International plan"].map(d)
df.head()
```

Almost the same thing can be done with the `replace` method.

<details>
<summary>Difference in treating values that are absent in the mapping dictionary</summary>

There's a slight difference. The `replace` method will not do anything with values not found in the mapping dictionary, while `map` will change them to `NaN` (which also promotes integer values to `float64`).

```{code-cell} ipython3
a_series = pd.Series(["a", "b", "c"])
print("replace:\n", a_series.replace({"a": 1, "b": 2}), sep="")
print("\nmap:\n", a_series.map({"a": 1, "b": 2}), sep="")
```

</details>




```{code-cell} ipython3
# With future.no_silent_downcasting=True, replace() preserves object dtype unless
# we call infer_objects(copy=False), which converts the column to bool like map() above.
df = df.replace({"Voice mail plan": d}).infer_objects(copy=False)
df.head()
```


### Grouping

In general, grouping data in Pandas works as follows:



```python
df.groupby(by=grouping_columns)[columns_to_show].function()
```


1. First, the `groupby` method divides the `grouping_columns` by their values. They become a new index in the resulting dataframe.
2. Then, columns of interest are selected (`columns_to_show`). If `columns_to_show` is not included, all non-grouping columns will be included.
3. Finally, one or several functions are applied to the obtained groups per selected columns.

Here is an example where we group the data according to the values of the `Churn` variable and display statistics of three columns in each group *(note that `describe(percentiles=[])` always retains the `50%` median)*:


```{code-cell} ipython3
columns_to_show = ["Total day minutes", "Total eve minutes", "Total night minutes"]

df.groupby(["Churn"])[columns_to_show].describe(percentiles=[])
```

Let’s do the same thing, but slightly differently by passing a list of functions to `agg()`:


```{code-cell} ipython3
columns_to_show = ["Total day minutes", "Total eve minutes", "Total night minutes"]

df.groupby(["Churn"])[columns_to_show].agg(["mean", "std", "min", "max"])
```


### Summary tables

Suppose we want to see how the observations in our dataset are distributed in the context of two variables – `Churn` and `International plan`. To do so, we can build a **contingency table** using the `crosstab` method:




```{code-cell} ipython3
pd.crosstab(df["Churn"], df["International plan"])
```


```{code-cell} ipython3
pd.crosstab(df["Churn"], df["Voice mail plan"], normalize=True)
```

We can see that for each additional service individually (International plan / Voice mail plan), most users are loyal and do not subscribe to it. *(Tip: pass `normalize="columns"` or `normalize="index"` instead of `True` to inspect conditional proportions within each column or row.)*

This will resemble **pivot tables** to those familiar with Excel. And, of course, pivot tables are implemented in Pandas: the `pivot_table` method takes the following parameters:

* `values` – a list of variables to calculate statistics for,
* `index` – a list of variables to group data by,
* `aggfunc` – what statistics we need to calculate for groups, e.g. sum, mean, maximum, minimum or something else.

Let’s take a look at the average number of day, evening, and night calls by area code:


```{code-cell} ipython3
df.pivot_table(
    ["Total day calls", "Total eve calls", "Total night calls"],
    ["Area code"],
    aggfunc="mean",
)
```


### DataFrame transformations

Like many other things in Pandas, adding columns to a `DataFrame` is doable in many ways.

For example, if we want to calculate the total number of calls for all users, let’s create the `total_calls` Series and paste it into the DataFrame:




```{code-cell} ipython3
total_calls = (
    df["Total day calls"]
    + df["Total eve calls"]
    + df["Total night calls"]
    + df["Total intl calls"]
)
df.insert(loc=len(df.columns), column="Total calls", value=total_calls)
# loc is the 0-based column index where the Series will be inserted;
# setting it to len(df.columns) appends the column at the very end of the DataFrame
df.head()
```

It is possible to add a column more easily without creating an intermediate Series instance:


```{code-cell} ipython3
df["Total charge"] = (
    df["Total day charge"]
    + df["Total eve charge"]
    + df["Total night charge"]
    + df["Total intl charge"]
)
df.head()
```

To delete columns or rows, use the `drop` method, passing the required indexes and the `axis` parameter (`1` if you delete columns, and nothing or `0` if you delete rows). The `inplace` argument tells whether to change the original DataFrame. With `inplace=False`, the `drop` method doesn't change the existing DataFrame and returns a new one with dropped rows or columns. With `inplace=True`, it alters the DataFrame.


```{code-cell} ipython3
# get rid of just created columns
df.drop(["Total charge", "Total calls"], axis=1, inplace=True)
# and here’s how you can delete rows
df.drop([1, 2]).head()
```

## 2. First attempt at predicting telecom churn


Let's see how churn rate is related to the *International plan* feature. We’ll do this using a `crosstab` contingency table and also through visual analysis with `Seaborn` (however, visual analysis will be covered more thoroughly in [the next topic](topic2_part1)).



```{code-cell} ipython3
pd.crosstab(df["Churn"], df["International plan"], margins=True)
```


```{code-cell} ipython3
# some imports to set up plotting
import matplotlib.pyplot as plt

# !pip install seaborn
import seaborn as sns

# import some nice vis settings
sns.set_theme()
# Graphics in the Retina format are more sharp and legible
%config InlineBackend.figure_format = 'retina'
```


```{code-cell} ipython3
sns.countplot(x="International plan", hue="Churn", data=df);
```

We observe that the churn rate is significantly higher with the *International Plan* (137 / 323 ≈ **42.4%** vs. 346 / 3010 ≈ **11.5%** without it). This is a noteworthy finding. Perhaps, high and poorly managed expenses for international calls cause conflicts and result in discontent among the telecom operator's customers.

Next, let’s look at another important feature – *Customer service calls*. Let’s also make a summary table and a picture.

```{code-cell} ipython3
pd.crosstab(df["Churn"], df["Customer service calls"], margins=True)
```

```{code-cell} ipython3
sns.countplot(x="Customer service calls", hue="Churn", data=df);
```

Although it's not so obvious from the summary table, it's easy to see from the above plot that the churn rate increases sharply from 4 customer service calls and above (138 / 267 ≈ **51.7%** vs. 345 / 3066 ≈ **11.3%** for 3 or fewer calls).

Now let's add a binary feature to our DataFrame – `Customer service calls > 3`. And once again, let's see how it relates to churn.


```{code-cell} ipython3
df["Many_service_calls"] = df["Customer service calls"] > 3

pd.crosstab(df["Many_service_calls"], df["Churn"], margins=True)
```

```{code-cell} ipython3
sns.countplot(x="Many_service_calls", hue="Churn", data=df);
```


Let’s construct another contingency table that relates *Churn* with both the *International plan* and the freshly created *Many_service_calls* feature.


```{code-cell} ipython3
pd.crosstab(df["Many_service_calls"] & df["International plan"], df["Churn"], margins=True)
```

Thus, by predicting that a customer will not remain loyal (*Churn*=1) if they have made more than 3 calls to the service center AND have added the *International Plan*, and predicting *Churn*=0 otherwise (and "otherwise" here means negation, i.e. *Customer service calls* <= 3 OR *International Plan* is not added), we anticipate an accuracy of 85.8% (we will only be incorrect 464 + 9 times, look at the contingency table above; and $1 - \frac{464 + 9}{3333} \approx 85.8\%$). This 85.8% accuracy, obtained through such straightforward reasoning, serves as a useful starting point (*baseline*) for the development of future machine learning models.

As we move on through this course, recall that, before the advent of machine learning, the data analysis process looked something like this. Let's recap what we've covered:

- The share of loyal clients in the dataset is 85.5%. The most naive model that always predicts a "loyal customer" on such data will guess right in about 85.5% of all cases. That is, the proportion of correct answers (*accuracy*) of subsequent models should be no less than this number, and will hopefully be significantly higher;
- With the help of a simple prediction that can be expressed by the following formula: `International plan = True & Customer Service calls > 3 => Churn = 1, else Churn = 0`, we can expect a guessing rate of 85.8%, which is just above 85.5% (a net gain of 10 correctly classified customers: 19 true positives vs. 9 false positives). Note that because the dataset is imbalanced (only 14.5% churn), accuracy barely moves even though this rule flags just 28 customers — achieving 19 / 28 ≈ 67.9% *precision* while catching only 19 / 483 ≈ 3.9% of all churners (*recall*). We'll revisit better evaluation metrics for imbalanced problems later in the course, and in Topic 3 we'll see how decision trees find such rules **automatically** based only on the input data;
- We got these two baselines without applying machine learning, and they’ll serve as the starting point for our subsequent models. If it turns out that with enormous effort, we increase accuracy by only 0.5%, say, then possibly we are doing something wrong, and it suffices to confine ourselves to a simple "if-else" model with two conditions;
- Before training complex models, it is recommended to wrangle the data a bit, make some plots, and check simple assumptions. Moreover, in business applications of machine learning, they usually start with simple solutions and then experiment with more complex ones.

```{figure} /_static/img/topic01/no_ml_meme.jpg
:name: no_ml
```

## 3. Useful resources

* The same notebook as an interactive web-based [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/topic-1-exploratory-data-analysis-with-pandas)
* ["Merging DataFrames with pandas"](https://github.com/Yorko/mlcourse.ai/blob/main/jupyter_english/tutorials/merging_dataframes_tutorial_max_palko.ipynb) – a tutorial by Max Palko within mlcourse.ai (the full list of tutorials is [here](https://mlcourse.ai/tutorials))
* ["Handle different dataset with dask and trying a little dask ML"](https://github.com/Yorko/mlcourse.ai/blob/main/jupyter_english/tutorials/dask_objects_and_little_dask_ml_tutorial_iknyazeva.ipynb) – a tutorial by Irina Knyazeva within mlcourse.ai
* [Course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
* Official Pandas [documentation](https://pandas.pydata.org/pandas-docs/stable/index.html)
* Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
<!--* Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-1-exploratory-data-analysis-with-pandas-de57880f1a68) based on this notebook-->
* If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/322626/) on [Habr](https://habr.com/ru/articles/) with ~ the same material. And a [lecture](https://youtu.be/dEFxoyJhm3Y) on YouTube
* [10 minutes to pandas](https://pandas.pydata.org/pandas-docs/stable/user_guide/10min.html)
* [Pandas cheatsheet PDF](https://github.com/pandas-dev/pandas/blob/main/doc/cheatsheet/Pandas_Cheat_Sheet.pdf)
* GitHub repos: [Pandas exercises](https://github.com/guipsamora/pandas_exercises/) and ["Effective Pandas"](https://github.com/TomAugspurger/effective-pandas) *(older pandas 0.x/1.x era, still useful for idioms)*
* [Scientific Python Lectures](https://lectures.scientific-python.org/index.html) - tutorials on pandas, numpy, matplotlib and scikit-learn
