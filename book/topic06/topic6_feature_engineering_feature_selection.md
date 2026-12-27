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

(topic06)=

# Topic 6. Feature Engineering and Feature Selection

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="mlcourse.ai banner" />

**[mlcourse.ai](../index.md) – Open Machine Learning Course**

Author: [Arseny Kravchenko](https://arseny.info/#about_me). Translated and edited by [Christina Butsko](https://www.linkedin.com/in/christinabutsko/), [Yury Kashnitsky](https://yorko.github.io/), [Egor Polusmak](https://www.linkedin.com/in/egor-polusmak/), [Anastasia Manokhina](https://www.linkedin.com/in/anastasiamanokhina/), [Anna Larionova](https://www.linkedin.com/in/anna-larionova-74434689/), [Evgeny Sushko](https://www.linkedin.com/in/evgenysushko/), and [Yuanyuan Pao](https://www.linkedin.com/in/yuanyuanpao/). This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

## Article outline

```{contents}
```

Before we move on to more complex algorithms, let’s take a detour and talk about data preparation. “Garbage in, garbage out” applies to machine learning too. A simple model trained on high-quality data can outperform a complicated ensemble trained on messy data.

We'll look at three related tasks:

* **Feature extraction and engineering:** turn raw data into features suitable for modeling.
* **Feature transformation:** change the representation of features to suit a model.
* **Feature selection:** remove unnecessary features.

This article contains little math but quite a bit of code. Some examples use RentHop data from the [Two Sigma Connect: Rental Listing Inquiries Kaggle competition](https://www.kaggle.com/c/two-sigma-connect-rental-listing-inquiries). The task is to predict the level of interest in a new rental listing (`low`, `medium`, or `high`). The competition uses multiclass log loss: the smaller, the better.

To download the data from Kaggle, you need an account and must accept the competition rules. The code below uses a local copy of `train.json` compressed as `renthop_train.json.gz`. If the file is missing, it downloads the [compressed copy](https://drive.google.com/file/d/1N8eav5HWd6A7rG0ZCRo7rNFryqZS4tVg/view?usp=sharing) with `gdown`. No need to unpack it: pandas reads gzip files directly. The paths here are relative to the topic folder in the course repository.

```{code-cell} ipython3
from pathlib import Path
from pprint import pprint

import numpy as np
import pandas as pd
```

```{code-cell} ipython3
data_file = Path("../../_static/data/renthop_train.json.gz")
if not data_file.is_file():
    import gdown

    data_file.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id="1N8eav5HWd6A7rG0ZCRo7rNFryqZS4tVg", output=str(data_file))

df = pd.read_json(data_file)
df["created"] = pd.to_datetime(df["created"])
df["interest_level"].value_counts()
```

## Feature Extraction

In practice, data rarely comes in the form of ready-to-use matrices. Sometimes it's enough to read a CSV file into a NumPy array. More often, we have to decide how to turn the raw data into features. Let's look at some examples.

### Texts

There are too many text processing methods to cover in one article. Let's start with **tokenization**: splitting text into units called tokens. These might be words, but the choice depends on the task. For instance, we might want to treat “Santa Barbara” as one place name or keep “rock'n'roll” intact. Even language-specific tokenizers can make mistakes, especially with slang or misspellings.

An optional next step is to normalize different forms of a word. *Stemming* applies rules to remove affixes, whereas *lemmatization* aims to recover the dictionary form of a word, often using grammatical information.

So, now that we have turned the document into a sequence of words, we can represent it with vectors. The easiest approach is called Bag of Words: we create a vector with the length of the vocabulary, compute the number of occurrences of each word in the text, and place that number of occurrences in the appropriate position in the vector. The process described looks simpler in code:

```{code-cell} ipython3
texts = ["i have a cat", "you have a dog", "you and i have a cat and a dog"]

words = sorted({word for sentence in texts for word in sentence.split()})
vocabulary = list(enumerate(words))

print("Vocabulary:", vocabulary)

def vectorize(tokens):
    return np.array([tokens.count(word) for word in words])

print("Vectors:")
for sentence in texts:
    print(vectorize(sentence.split()))
```

Here is an illustration of the process:

<img src="../../_static/img/topic6_bag_of_words.png" alt="Mapping tokens from a sentence to counts in a fixed vocabulary" style="width: 50%;">

This is an extremely naive implementation. In practice, you need to consider stop words, the maximum length of the vocabulary, more efficient data structures (usually text data is converted to a sparse vector), etc.

A bag of individual words loses word order. “I have no cows” and “No, I have cows” mean opposite things, but after lowercasing and ignoring punctuation they have identical word counts. We can capture local order with **n-grams**, sequences of $n$ consecutive tokens. Compare unigrams alone with unigrams plus bigrams. We adjust `CountVectorizer`'s default pattern to keep one-letter words like “I”.

```{code-cell} ipython3
from sklearn.feature_extraction.text import CountVectorizer

sentences = ["No, I have cows", "I have no cows"]
token_pattern = r"(?u)\b\w+\b"
vect = CountVectorizer(token_pattern=token_pattern, ngram_range=(1, 1))
vect.fit_transform(sentences).toarray()
```

```{code-cell} ipython3
vect.vocabulary_
```

```{code-cell} ipython3
vect = CountVectorizer(token_pattern=token_pattern, ngram_range=(1, 2))
vect.fit_transform(sentences).toarray()
```

```{code-cell} ipython3
vect.vocabulary_
```

The bigrams “have cows” and “have no” now distinguish the sentences. We can also generate character n-grams. These allow related words or misspellings to share features. Here `char_wb` forms character trigrams inside word boundaries, padding each word with spaces.

```{code-cell} ipython3
from scipy.spatial.distance import euclidean

vect = CountVectorizer(ngram_range=(3, 3), analyzer="char_wb")

n1, n2, n3, n4 = vect.fit_transform(
    ["andersen", "petersen", "petrov", "smith"]
).toarray()

euclidean(n1, n2), euclidean(n2, n3), euclidean(n3, n4)
```

A word that occurs in only a few documents may help distinguish them from the rest. **TF-IDF** (term frequency–inverse document frequency) gives such words more weight than words that occur everywhere. Let $D$ be a corpus of documents, $d$ one document, $\mathrm{tf}(t,d)$ the count of term $t$ in $d$, and $\mathrm{df}(t,D)$ the number of documents in $D$ that contain $t$. With [scikit-learn's default smoothing](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting), the weights before normalization are

$$\mathrm{idf}(t,D) = \log\frac{1+|D|}{1+\mathrm{df}(t,D)} + 1,$$

$$\mathrm{tfidf}(t,d,D) = \mathrm{tf}(t,d)\,\mathrm{idf}(t,D).$$

A term present in every document therefore has an IDF of 1. By default, `TfidfVectorizer` then scales each nonzero document vector to unit Euclidean length. When evaluating a model, learn the vocabulary and IDF on the training documents only.

We can use the same idea outside text problems: count websites visited during each session in the [“Alice” competition](https://www.kaggle.com/c/catch-me-if-you-can-intruder-detection-through-webpage-session-tracking2), or apps used by each phone owner.

Bag-of-words features make a useful baseline. Another option is a **word embedding**: a dense vector, often with a few hundred dimensions. Examples include [Word2Vec](https://arxiv.org/abs/1310.4546), [GloVe](https://aclanthology.org/D14-1162/), and [fastText](https://arxiv.org/abs/1607.01759).

Word2Vec learns from the contexts in which words appear. Words used in similar contexts tend to have similar vectors. In a classic analogy, the vector for “king” minus the vector for “man” plus the vector for “woman” may be close to the vector for “queen”. This is an approximate empirical pattern, not an identity or evidence that the model understands the words.

![An illustration of arithmetic with word vectors](https://cdn-images-1.medium.com/v2/resize:fit:800/1*K5X4N-MJKt8FGFtrTHwidg.gif)

Training embeddings from scratch often requires a large corpus. You can also start with [pretrained vectors](https://github.com/3Top/word2vec-api#where-to-get-a-pretrained-model).

Similar methods are applied in other areas such as bioinformatics. An unexpected application is [food2vec](https://jaan.io/food2vec-augmented-cooking-machine-intelligence/). You can probably think of a few other fresh ideas; the concept is universal enough.

### Images

Before deep learning became popular, image feature extraction was a field of its own. Practitioners designed features to detect corners, edges, and color distributions. [Haar-like features](https://en.wikipedia.org/wiki/Haar-like_feature), for example, compare intensities in neighboring rectangular regions. Convolutional networks also detect local patterns, but learn their filters from data. For classical approaches see [scikit-image](https://scikit-image.org/docs/stable/api/skimage.feature.html).

You don't have to train a convolutional network from scratch. For *feature extraction*, remove the original classification head and use the output of the pretrained network as input to another classifier. For *fine-tuning*, train a new head for your task and update some or all of the pretrained layers as well.

**Optional example: extracting an image embedding with ResNet50.** This example requires [Keras](https://keras.io/api/applications/), a compatible backend, and pretrained ImageNet weights (downloaded on first use). These are not part of the course environment, so the book doesn't execute this block. We'll use the floor plan shown below. For a new task, choose training images similar to the ones you expect to encounter.

```python
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.utils import img_to_array, load_img

# Drop the classification head and average each feature map over its spatial axes.
resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg")
img = load_img("../../_static/img/topic6_apartment_plan.jpg", target_size=(224, 224))

# Add a batch dimension: (batch_size, height, width, channels).
x = np.expand_dims(img_to_array(img), axis=0)
features = resnet.predict(preprocess_input(x))
print(features.shape)  # (1, 2048): one feature vector for this image
```

<img src="https://cdn-images-1.medium.com/v2/resize:fit:800/1*Iw_cKFwLkTVO2SPrOZU2rQ.png" alt="Replacing a pretrained network’s output layer for a new classification task" style="width: 60%;">

*Here's a classifier trained on one dataset and adapted for a different one by "detaching" the last layer and adding a new one instead.*

Handcrafted features are still useful. When predicting the popularity of a rental listing, we might hypothesize that brighter apartments attract more attention. The [mean grayscale pixel value](https://pillow.readthedocs.io/en/stable/reference/ImageStat.html) of a photo is one rough proxy for brightness, although exposure settings also affect it.

For text in an image, try optical character recognition (OCR) with [pytesseract](https://github.com/madmaze/pytesseract). These examples require the Tesseract executable and English language data on your system.

```{code-cell} ipython3
import pytesseract
from PIL import Image

# Read the text in the bag-of-words diagram above.
image_dir = Path("../../_static/img")
with Image.open(image_dir / "topic6_bag_of_words.png") as img:
    text = pytesseract.image_to_string(img)

print(text)
```

Let's see how well OCR handles a more challenging image: a floor plan with labels, lines, and symbols.

```{figure} /_static/img/topic6_apartment_plan.jpg
:alt: Apartment floor plan with room names and dimensions
:width: 444px
```

```{code-cell} ipython3
with Image.open(image_dir / "topic6_apartment_plan.jpg") as img:
    print(pytesseract.image_to_string(img))
```

Compare the output with the floor plan. OCR may pick up room names but misread the dimensions. Review the errors before relying on the extracted features.

Images may also contain EXIF metadata such as the camera model, resolution, flash settings, GPS coordinates, and editing software. These fields can be useful without any pixel analysis, but may be missing or sensitive.

### Geospatial data

Geospatial data often comes as addresses or pairs of coordinates (latitude, longitude). *Geocoding* maps an address to coordinates, while *reverse geocoding* finds an address or place near a point. The two operations are not exact inverses. Services such as Google Maps and OpenStreetMap's Nominatim differ in coverage and accuracy. Libraries like [geopy](https://github.com/geopy/geopy) provide a common interface to these services.

For large datasets, remote requests can be slow or subject to usage limits. You might host your own geocoder. If a nearby town or city is enough, `reverse_geocoder` can look up places offline. It uses a nearest-neighbor search on latitude and longitude, not a street address lookup. Here are the first two results:

```{code-cell} ipython3
import reverse_geocoder as revgc

# Load the bundled city database once and close the file after reading it.
with open(revgc.rel_path(revgc.RG_FILE), encoding="utf-8", newline="") as cities:
    geocoder = revgc.RGeocoder(mode=1, stream=cities)

results = geocoder.query(list(zip(df.latitude, df.longitude)))
pprint(results[:2])
```

Look out for typos in addresses and implausible coordinates. GPS measurements can be unreliable in tunnels or between tall buildings. Wi-Fi positioning can also produce apparent jumps: if an access point moves, a database may still associate it with its old location. Even a precise-looking pair of coordinates can be a placeholder; for example, `(0, 0)` is not a plausible location for a New York apartment.

Here's where domain knowledge comes in. For a rental listing, you might consider the distance to the nearest subway stop or grocery store, the number of stories in the building, or the number of ATMs nearby. Outside a city, elevation might be more useful.

If two points are connected by a route, consider road distance, the number of turns, traffic lights, junctions, or bridges. In one of my own tasks, I used a feature called “road complexity”: the road distance divided by the great-circle distance between the endpoints. Use the same units for both distances and handle coincident endpoints separately to avoid division by zero.

### Date and time

You would think that date and time are standardized because of their prevalence, but, nevertheless, some pitfalls remain.

Let's start with the day of the week. Pandas numbers weekdays from Monday (0) to Sunday (6). We can one-hot encode these values if we want seven indicator columns. Here we keep the day number and add a separate binary feature for Saturday and Sunday.

```{code-cell} ipython3
df["dow"] = df["created"].dt.day_of_week
df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
```

Some tasks may require additional calendar features. For example, cash withdrawals can be linked to a pay day; the purchase of a metro card, to the beginning of the month. In general, when working with time series data, it is a good idea to have a calendar with public holidays, abnormal weather conditions, and other important events.

> Q: What do Chinese New Year, the New York marathon, and the Trump inauguration have in common?

> A: They all need to be put on the calendar of potential anomalies.

The hour of the day is **cyclic**. With a numeric encoding, 23:00 and 00:00 are 23 units apart, even though midnight is only an hour away. One-hot encoding treats every pair of different hours as equally far apart. Neither captures how close 23:00 is to midnight.

Instead, we can place each hour on a circle and use the two coordinates as features.

```{code-cell} ipython3
def make_harmonic_features(value, period=24):
    angle = value * (2 * np.pi / period)
    return np.cos(angle), np.sin(angle)
```

This transformation preserves cyclic proximity, not the original distances. For a shortest time gap of $\Delta$ hours on a 24-hour clock, the Euclidean distance on the unit circle is $2\sin(\pi\Delta/24)$. The two-hour gaps from 23:00 to 01:00 and from 09:00 to 11:00 give the same distance. A 12-hour gap gives the maximum distance of 2.

```{code-cell} ipython3
euclidean(make_harmonic_features(23), make_harmonic_features(1))
```

```{code-cell} ipython3
euclidean(make_harmonic_features(9), make_harmonic_features(11))
```

```{code-cell} ipython3
euclidean(make_harmonic_features(9), make_harmonic_features(21))
```

The choice of encoding can matter for distance-based methods such as k-nearest neighbors and k-means. Compare encodings on validation data to see whether they help with your task.

### Time series, web, etc.

For time series, [tsfresh](https://github.com/blue-yonder/tsfresh) can generate many features automatically. When forecasting, compute features from observations available at the time of prediction, not from the entire series.

With web data, a user-agent string may tell us about the operating system, device type, and browser. Here is an example:

```{code-cell} ipython3
import user_agents

ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Ubuntu Chromium/56.0.2924.76 Chrome/56.0.2924.76 Safari/537.36"
ua = user_agents.parse(ua)

print("Is a bot? ", ua.is_bot)
print("Is mobile? ", ua.is_mobile)
print("Is PC? ", ua.is_pc)
print("OS Family: ", ua.os.family)
print("OS Version: ", ua.os.version)
print("Browser Family: ", ua.browser.family)
print("Browser Version: ", ua.browser.version)
```

A feature you might try is the gap between the reported browser version and the latest release **at the time of the session**. A large gap might reflect delayed updates, but user-agent strings can also be incomplete or inaccurate.

Other possible features include the referrer and the [Accept-Language header](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Accept-Language). Where privacy rules permit, an IP address may give a rough indication of location or provider. These estimates can be wrong because of proxies, travel, or outdated databases. A mismatch between language and apparent location is not evidence of suspicious behavior.

## Feature transformations

### Normalization and changing distribution

A strictly increasing transformation preserves the order of feature values. For a decision tree that considers every possible split on one feature at a time, the same partitions of the training data remain available. This helps explain why trees and tree ensembles usually need little scaling. Rounding, approximate splits, and the placement of thresholds between training values can still affect predictions.

A nonlinear transformation such as `np.log` can compress a long right tail or make a relationship more nearly linear. It cannot recover a number that has already overflowed to infinity. Nor do {ref}`linear models <topic04_part1>` generally require normally distributed features. For example, a normality assumption used in classical linear regression inference concerns the errors conditional on the features.

Scale matters for {ref}`k-nearest neighbors <topic03>`. Suppose we want to predict the cost of an apartment from its distance to the city center and its number of rooms. The distance can be thousands of meters, whereas the number of rooms rarely exceeds five. Without scaling, a difference of just ten meters could outweigh a difference of several rooms in the Euclidean distance.

A common solution is **standardization** (z-score normalization). For a nonconstant feature with training mean $\mu$ and training standard deviation $\sigma$, compute

$$ \large z= \frac{x-\mu}{\sigma} $$

Fit the scaler on the training set and use the same mean and standard deviation for new observations. Standardization changes the center and scale, not the shape of the distribution. To see this, compare the Shapiro–Wilk normality test before and after scaling a sample from a skewed beta distribution.

```{code-cell} ipython3
from scipy.stats import beta, shapiro
from sklearn.preprocessing import StandardScaler

data = beta(1, 10).rvs(1000, random_state=17).reshape(-1, 1)
shapiro(data)
```

```{code-cell} ipython3
shapiro(StandardScaler().fit_transform(data))
```

Both p-values are far below 0.05, so at the 5% significance level we reject the null hypothesis of normality in both cases.

Standardization is **sensitive to outliers**. In the next example, 100 pulls up the mean and inflates the standard deviation, squeezing the other standardized values into a narrow interval. Compare the output of `StandardScaler` with the formula above:

```{code-cell} ipython3
data = np.array([1, 1, 0, -1, 2, 1, 2, 3, -2, 4, 100], dtype=float).reshape(-1, 1)
StandardScaler().fit_transform(data)
```

```{code-cell} ipython3
(data - data.mean()) / data.std()
```

Another option is **min-max scaling**. By default, it maps the minimum and maximum of a nonconstant training feature to 0 and 1, respectively. New observations can fall outside $[0, 1]$ if they lie beyond the training range.

$$ \large X_{norm}=\frac{X-X_{min}}{X_{max}-X_{min}} $$

```{code-cell} ipython3
from sklearn.preprocessing import MinMaxScaler

MinMaxScaler().fit_transform(data)
```

```{code-cell} ipython3
(data - data.min()) / (data.max() - data.min())
```

Notice how 100 stretches the range here too: all the other values are mapped into the bottom 6% of the interval. If outliers are a concern, consider a `RobustScaler`, which uses the median and interquartile range. Min-max scaling is useful when a particular range matters, for instance mapping image intensities to the interval $[0, 255]$ for display.

A nonlinear transformation can change the shape of the distribution. For example, the logarithm of a [lognormally distributed](https://en.wikipedia.org/wiki/Log-normal_distribution) variable is normally distributed.

```{code-cell} ipython3
from scipy.stats import lognorm

data = lognorm(s=1).rvs(1000, random_state=17)
shapiro(data)
```

```{code-cell} ipython3
shapiro(np.log(data))
```

Here the p-value rises to about 0.40 after taking logs. We no longer reject normality at the 5% level. That alone does not prove that a distribution is normal.

Salaries and prices are examples of positive quantities that may have long right tails. A log transform can help even if the distribution is not exactly lognormal. For real-valued output, `np.log(x)` needs positive inputs. For nonnegative counts that include zeros, try `np.log1p(x)`. Other options include the [Box–Cox transformation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.boxcox.html) (the logarithm is a special case) and the [Yeo–Johnson transformation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.yeojohnson.html), which also works with zero and negative values.

A [normal Q–Q plot](https://en.wikipedia.org/wiki/Q%E2%80%93Q_plot) compares sample quantiles with the corresponding theoretical quantiles of a normal distribution. For a roughly normal sample, the points should fall close to a straight line. Compare these plots of a more strongly skewed lognormal sample before and after a log transformation:

```{figure} /_static/img/topic6_qq_lognorm.png
:name: qq_lognorm
:alt: Q–Q plot curving sharply upward in the right tail

Normal Q–Q plot for a lognormal sample.
```

```{figure} /_static/img/topic6_qq_log.png
:name: qq_log
:alt: Q–Q plot with points close to a straight line after the log transformation

Normal Q–Q plot for the same sample after taking logarithms.
```

Now let's look at the RentHop prices. For clarity, we'll keep only prices above 500 and at most 20,000. This is an exploratory plot, not a training step. In each plot `fit=True` standardizes the sample for comparison with the standard normal distribution, and `line="45"` adds a diagonal reference line.

```{code-cell} ipython3
import statsmodels.api as sm

price = df.loc[(df["price"] > 500) & (df["price"] <= 20_000), "price"].to_numpy()
price_log = np.log(price)
price_mm = MinMaxScaler().fit_transform(price.reshape(-1, 1)).ravel()
price_z = StandardScaler().fit_transform(price.reshape(-1, 1)).ravel()
```

Original prices:

```{code-cell} ipython3
sm.qqplot(price, fit=True, line="45");
```

After `StandardScaler`, the shape is unchanged:

```{code-cell} ipython3
sm.qqplot(price_z, fit=True, line="45");
```

After `MinMaxScaler`, the shape is also unchanged:

```{code-cell} ipython3
sm.qqplot(price_mm, fit=True, line="45");
```

After taking logs, the points are closer to the diagonal, but departures remain:

```{code-cell} ipython3
sm.qqplot(price_log, fit=True, line="45");
```

A straighter Q–Q plot does not guarantee a better model. To choose between transformations, compare performance on validation data.

### Interactions

We can also combine features using domain knowledge. In the rental listing problem, the price per bedroom might be more informative than the total price alone. Some listings are studios with zero bedrooms. To avoid dividing by zero, we'll count those as half a bedroom. This is a modeling choice, not a literal room count.

```{code-cell} ipython3
rooms = df["bedrooms"].clip(lower=0.5)
df["price_per_bedroom"] = df["price"] / rooms
```

When there are few features we can generate interactions systematically, then use feature selection to weed out unnecessary terms. For example, [PolynomialFeatures](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html) can add products such as $x_1 x_2$ to a linear model. This lets the effect of one feature depend on another. The number of terms grows quickly with the number of features and the polynomial degree.

### Filling in the missing values

Some estimators handle missing values directly; others require complete inputs. Before filling gaps, check which values are missing and why. A missing value may signal a data processing error or carry information of its own. For example, a missing bedroom count does not necessarily mean the listing is a studio.

Options include:

* Use a separate category such as `"missing"` for a categorical variable.
* Fill numeric gaps with the training mean or median, or categorical gaps with the training mode.
* Add a binary missingness indicator. An out-of-range sentinel can also let a tree isolate missing values, but may distort distances or linear relationships.
* For ordered data, carry forward the last known observation when appropriate. In a forecast, never fill a gap with a future observation that wouldn't be available at prediction time.

Use [pandas.DataFrame.fillna](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.fillna.html) for a specified fill value or [sklearn.impute.SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html) to learn fill values within a pipeline. Fitting the imputer on each training fold keeps validation data out of those estimates.

## Feature selection

Why get rid of features? First, hundreds of unnecessary features can be expensive to collect, store, and process. Second, some models pick up spurious patterns in noisy features and overfit.

### Statistical approaches

A feature that is constant across the training set cannot distinguish those observations. `VarianceThreshold` keeps features with variance **strictly above** a chosen threshold (zero by default). A larger threshold can remove nearly constant features, but low variance does not imply low predictive value: a rare event may be highly informative. Variance also depends on the units of measurement.

Let's see how many columns survive three thresholds on the same synthetic dataset:

```{code-cell} ipython3
from sklearn.datasets import make_classification
from sklearn.feature_selection import VarianceThreshold

x_data_generated, y_data_generated = make_classification(random_state=17)
x_data_generated.shape
```

```{code-cell} ipython3
VarianceThreshold(0.7).fit_transform(x_data_generated).shape
```

```{code-cell} ipython3
VarianceThreshold(0.8).fit_transform(x_data_generated).shape
```

```{code-cell} ipython3
VarianceThreshold(0.9).fit_transform(x_data_generated).shape
```

We start with 20 features. Thresholds of 0.7 and 0.8 each keep 19; a threshold of 0.9 keeps 16. These counts describe the full sample only.

A [univariate statistical filter](https://scikit-learn.org/stable/modules/feature_selection.html#univariate-feature-selection) can also use the labels. `SelectKBest(f_classif, k=5)` keeps the five features with the highest ANOVA F-statistics, comparing variation between classes with variation within classes. It evaluates features individually, so it can miss interactions.

Let's compare these selectors with logistic regression on all features. **Fit the selector inside each training fold** using a pipeline. Ranking features on the full dataset would let validation labels influence selection. Even a variance filter should estimate variances on training rows only.

```{code-cell} ipython3
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

def mean_log_loss(model):
    scores = cross_val_score(
        model, x_data_generated, y_data_generated, scoring="neg_log_loss", cv=5
    )
    return -scores.mean()
```

Scikit-learn maximizes scores, so `neg_log_loss` returns the negative of the loss. We reverse the sign to report mean log loss across the same five folds. **Lower is better.**

```{code-cell} ipython3
logit = LogisticRegression(solver="lbfgs")
```

```{code-cell} ipython3
mean_log_loss(logit)
```

```{code-cell} ipython3
mean_log_loss(make_pipeline(SelectKBest(f_classif, k=5), logit))
```

```{code-cell} ipython3
mean_log_loss(make_pipeline(VarianceThreshold(0.9), logit))
```

On this synthetic sample, both filters improve on the baseline (about 0.144). The five-feature model scores about 0.126 and the variance filter about 0.140. These small differences need not hold for other samples.

### Selection by modeling

Another approach is to rank features using a fitted model. A {ref}`random forest <topic05_part2>` provides feature importances. An L1-regularized linear model can shrink some coefficients to zero. Importance depends on the fitted model: a feature that looks unimportant to a simple model may still be valuable to a more complex one.

Here `SelectFromModel` keeps features whose importance in a random forest is at least the mean importance. The forest is fitted separately inside each training fold. Compare logistic regression, the forest itself, and logistic regression with forest-based selection:

```{code-cell} ipython3
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

rf = RandomForestClassifier(n_estimators=10, random_state=17)
pipe = make_pipeline(SelectFromModel(rf), logit)

print("Logistic regression:", mean_log_loss(logit))
print("Random forest:", mean_log_loss(rf))
print("Logistic regression with selection:", mean_log_loss(pipe))
```

Does selection still help if we standardize the features first?

```{code-cell} ipython3
pipe1 = make_pipeline(StandardScaler(), SelectFromModel(rf), logit)
pipe2 = make_pipeline(StandardScaler(), logit)

print("Scaled logistic regression with selection:", mean_log_loss(pipe1))
print("Scaled logistic regression:", mean_log_loss(pipe2))
```

Here selection still lowers the mean log loss, from about 0.156 to 0.135. Scaling alone did not help. On other datasets, discarding features may make performance worse.

### Grid search

[Exhaustive feature selection](https://rasbt.github.io/mlxtend/user_guide/feature_selection/ExhaustiveFeatureSelector/) evaluates every candidate subset using the same validation scheme. With $p$ features there are $2^p-1$ nonempty subsets. The best validation score need not generalize: searching many subsets increases the chance of finding one that looks good by accident.

[Sequential feature selection](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html) reduces the search cost. *Forward selection* starts with no features and adds the feature that gives the best score at each step. *Backward selection* starts with all features and removes the feature whose removal gives the best score. Stop at a chosen number of features or when improvement falls below a specified tolerance. These greedy searches can miss the best subset because they don't revisit earlier choices.

Let's use backward selection to retain three features. The result lists zero-based column indices. The selector uses five-fold cross-validation to compare candidate subsets; this is not an independent estimate of the final model's performance.

```{code-cell} ipython3
from sklearn.feature_selection import SequentialFeatureSelector

selector = SequentialFeatureSelector(
    logit, n_features_to_select=3, direction="backward", scoring="neg_log_loss", cv=5
)
selector.fit(x_data_generated, y_data_generated)
selector.get_support(indices=True)
```

To estimate performance, reserve a test set before selection or put the entire selection procedure inside an outer cross-validation loop. For another practical example, see this [Kaggle Notebook](https://www.kaggle.com/code/arsenyinfo/easy-feature-selection-pipeline-0-55-at-lb).
