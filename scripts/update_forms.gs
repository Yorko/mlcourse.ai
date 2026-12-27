/**
 * Google Apps Script to synchronize mlcourse.ai demo assignment Google Forms
 * with verified answer options from executing the solution notebooks.
 *
 * Usage:
 *   1. Open https://script.google.com and create a new project.
 *   2. Paste this file and run previewForms5To10() to check the matches and keys.
 *   3. Review the logs, then run updateForms5To10() for quizzes 05, 07 and 09.
 *      Demos 06, 08 and 10 are open-ended exercises without graded forms.
 *      For earlier quizzes use previewForms1To4() and updateForms1To4().
 *      updateAllForms() applies both groups.
 *
 * Match title prefixes from the public forms. Keep the complete option lists:
 * setChoices replaces every existing choice. Replacement titles must retain
 * the prefix so a second run still matches.
 *
 * NOTE: Form edits require edit permission on each Google Form ID below.
 */

const FORM_SPECS = [
  {
    name: "Assignment 01 (UCI Adult / Pandas)",
    formId: "1uY7MpI2trKx6FLWZte0uVh3ULV4Cm_tDud0VDFGCOKg",
    questions: [
      {
        match: "1. How many men and women",
        options: [
          "10771 men and 21790 women",
          "21790 men and 10771 women",
          "21709 men and 10852 women",
          "21970 men and 10591 women",
        ],
        correct: ["21790 men and 10771 women"],
      },
      {
        match: "2. What is the average age",
        options: ["35.00", "38.58", "36.86", "39.43"],
        correct: ["36.86"],
      },
      {
        match: "3. What is the percentage of German citizens",
        options: ["0.04%", "0.24%", "4.21%", "0.42%"],
        correct: ["0.42%"],
      },
      // The solution computes both groups together; the form asks separately.
      {
        match: "4. What are the mean and standard deviation of age",
        options: ["44 ± 10.5 years", "37 ± 14.0 years", "44 ± 14.0 years", "39 ± 13.6 years"],
        correct: ["44 ± 10.5 years"],
      },
      {
        match: "5. What are the mean and standard deviation of age",
        title: "5. What are the mean and standard deviation of age for those who earn 50K or less per year?",
        options: ["37 ± 14.0 years", "38 ± 14.0 years", "39 ± 15.0 years", "40 ± 15.0 years"],
        correct: ["37 ± 14.0 years"],
      },
      {
        match: "6. Is it true that people who earn more than 50K",
        title: "6. Is it true that people who earn more than 50K all have one of these education levels: Bachelors, Prof-school, Assoc-acdm, Assoc-voc, Masters, or Doctorate?",
        options: ["Yes", "No"],
        correct: ["No"],
      },
      {
        match: "7. Find the maximum age of men",
        options: ["78", "80", "82", "90"],
        correct: ["82"],
      },
      {
        match: "8. Among whom is the proportion",
        title: "8. Among whom is the proportion of those who earn a lot (>50K) greater: married or single men (marital-status feature)? Consider as married those who have a marital-status starting with Married (Married-civ-spouse, Married-spouse-absent or Married-AF-spouse), the rest are considered single.",
        options: ["Married men", "Single men"],
        correct: ["Married men"],
      },
      {
        match: "9. What is the maximum number of hours",
        options: [
          "99 hours/week, 85 people, 25% earn >50K",
          "99 hours/week, 85 people, 29% earn >50K",
          "99 hours/week, 85 people, 71% earn >50K",
          "98 hours/week, 85 people, 29% earn >50K",
        ],
        correct: ["99 hours/week, 85 people, 29% earn >50K"],
      },
      {
        match: "10. Count the average time of work",
        options: [
          "<=50K: 47.96, >50K: 41.00",
          "<=50K: 40.00, >50K: 45.00",
          "<=50K: 41.00, >50K: 47.96",
          "<=50K: 38.84, >50K: 45.47",
        ],
        correct: ["<=50K: 41.00, >50K: 47.96"],
      },
    ],
  },
  {
    name: "Assignment 02 (Cardiovascular Disease Data)",
    formId: "13cE_tSIb6hsScQvvWUJeu1MEHE5L6vnxQUbDYpXsf24",
    questions: [
      {
        match: "1.1. How many men and women are present",
        title: "1.1. How many men and women are present in this dataset? Values of the `gender` feature were not given (whether \"1\" stands for women or for men) – figure this out by analyzing height, making the assumption that men are taller on average.",
        options: [
          "45530 women and 24470 men",
          "45530 men and 24470 women",
          "45470 women and 24530 men",
          "45470 men and 24530 women",
        ],
        correct: ["45530 women and 24470 men"],
      },
      {
        match: "1.2. Who more often report consuming alcohol",
        options: ["women", "men"],
        correct: ["men"],
      },
      {
        match: "1.3. What's the rounded difference between the percentages",
        options: ["4", "16", "20", "24"],
        correct: ["20"],
      },
      {
        match: "1.4. What's the rounded difference between median values",
        options: ["5", "10", "15", "20"],
        correct: ["20"],
      },
      {
        match: "1.5. Calculate fractions of ill people",
        title: "1.5. Calculate fractions of ill people (with CVD) in the two groups described in the task (smoking men aged 60–64: lower-risk ap_hi < 120, cholesterol == 1 vs. higher-risk 160 <= ap_hi < 180, cholesterol == 3). What's the ratio of the higher-risk fraction to the lower-risk fraction (rounded to the nearest integer)?",
        options: ["1", "2", "3", "4"],
        correct: ["3"],
      },
      {
        match: "1.6. Choose the correct statements",
        type: "CHECKBOX",
        options: [
          "Median BMI in the sample is within boundaries of normal values.",
          "Women's BMI is on average higher than men's.",
          "Healthy people have higher median BMI than ill people.",
          "In the segment of healthy and non-drinking men BMI is closer to the norm than in the segment of healthy and non-drinking women",
        ],
        correct: [
          "Women's BMI is on average higher than men's.",
          "In the segment of healthy and non-drinking men BMI is closer to the norm than in the segment of healthy and non-drinking women",
        ],
      },
      {
        match: "1.7. What percent of the original data",
        options: ["8", "9", "10", "11"],
        correct: ["10"],
      },
      {
        match: "2.1. Which pair of features has the strongest Pearson",
        options: [
          "Cardio, Cholesterol",
          "Height, Smoke",
          "Smoke, Alco",
          "Height, Weight",
        ],
        correct: ["Height, Smoke"],
      },
      {
        match: "2.2. Which pair of features has the strongest Spearman",
        options: [
          "Height, Weight",
          "Age, Weight",
          "Cholesterol, Gluc",
          "Cardio, Cholesterol",
          "Ap_hi, Ap_lo",
          "Smoke, Alco",
        ],
        correct: ["Ap_hi, Ap_lo"],
      },
      {
        match: "2.3. Why do these features have strong rank correlation",
        options: [
          "Inaccuracies in the data (data acquisition errors).",
          "Relation is wrong, these features should not be related.",
          "Nature of the data.",
        ],
        correct: ["Nature of the data."],
      },
      {
        match: "2.4. What is the smallest age",
        options: ["44", "55", "64", "70"],
        correct: ["55"],
      },
    ],
  },
  {
    name: "Assignment 03 (Decision Trees)",
    formId: "1wfWYYoqXTkZNOPy1wpewACXaj2MZjBdLOL58htGWYBA",
    questions: [
      {
        match: "3.1. What is the entropy S0",
        options: ["0.811", "0.918", "0.985", "1.000"],
        correct: ["0.985"],
      },
      {
        match: "3.2. Let's split the data",
        title: "3.2. Let's split the data on Looks_handsome. Select the three correct values: entropy S1 for 1, entropy S2 for 0, and information gain IG (in bits).",
        type: "CHECKBOX",
        options: ["S1 = 0.811", "S1 = 0.918", "S2 = 0.811", "S2 = 0.918", "IG = 0.128", "IG = 0.161"],
        correct: ["S1 = 0.811", "S2 = 0.918", "IG = 0.128"],
      },
      {
        match: "3.3. What is the entropy",
        options: ["0.592", "0.961", "0.993", "1.000"],
        correct: ["0.961"],
      },
      {
        match: "3.4. What is the entropy of a fair",
        options: ["0", "1", "2.585", "3.125", "0.167"],
        correct: ["2.585"],
      },
      {
        match: "3.5. What is the information gain",
        options: ["0.182", "0.175", "0.161", "0.158"],
        correct: ["0.161"],
      },
      {
        match: "3.6. What is the test set accuracy",
        options: ["0.759", "0.845", "0.858", "0.862"],
        correct: ["0.845"],
      },
      {
        match: "3.7. What is the test set accuracy",
        options: ["0.910", "0.858", "0.848", "0.791"],
        correct: ["0.858"],
      },
    ],
  },
  {
    name: "Assignment 04 (Wine Regression)",
    formId: "1aHyK58W6oQmNaqEfvpLTpo6Cb0-ntnvJ18rZcvclkvw",
    questions: [
      {
        match: "1. What are mean squared errors of model predictions",
        options: ["0.558 and 0.584", "0.572 and 0.513", "0.612 and 0.624", "0.603 and 0.601"],
        correct: ["0.558 and 0.584"],
      },
      {
        match: "2. Which feature",
        title: "2. Which feature has the largest absolute coefficient in this linear regression model?",
        options: ["alcohol", "residual sugar", "density", "volatile acidity"],
        correct: ["density"],
      },
      {
        match: "3. Which feature",
        title: "3. Which feature has a zero coefficient in the tuned LASSO model?",
        options: ["fixed acidity", "citric acid", "total sulfur dioxide", "density"],
        correct: ["citric acid"],
      },
      {
        match: "4. What are mean squared errors of tuned LASSO",
        title: "4. What are mean squared errors of tuned LASSO predictions on train and holdout sets?",
        options: ["0.481 and 0.461", "0.558 and 0.583", "0.572 and 0.512", "0.437 and 0.429"],
        correct: ["0.558 and 0.583"],
      },
      {
        // The scaler is fitted separately in each CV fold: 0.414648839 rounds to 0.415.
        match: "5. What are mean squared errors of RF model",
        options: [
          "train: 0.053, cv: 0.372, holdout: 0.415",
          "train: 0.054, cv: 0.398, holdout: 0.366",
          "train: 0.558, cv: 0.560, holdout: 0.583",
          "train: 0.053, cv: 0.415, holdout: 0.372",
        ],
        correct: ["train: 0.053, cv: 0.415, holdout: 0.372"],
      },
      {
        match: "6. What are mean squared errors of tuned RF model",
        options: [
          "cv: 0.415, holdout: 0.372",
          "cv: 0.366, holdout: 0.398",
          "cv: 0.398, holdout: 0.366",
          "cv: 0.054, holdout: 0.366",
        ],
        correct: ["cv: 0.398, holdout: 0.366"],
      },
      {
        match: "7. What is the most important feature",
        title: "7. What is the most important feature according to the tuned Random Forest model?",
        options: ["density", "volatile acidity", "free sulfur dioxide", "alcohol"],
        correct: ["alcohol"],
      },
    ],
  },
  {
    name: "Assignment 05 (Credit Scoring Logit & RF)",
    formId: "1gKt0DA4So8ohKAHZNCk58ezvg7K_tik26d9QND7WC6M",
    questions: [
      {
        match: "5.1. There are 5 jurors",
        options: ["70.00%", "83.20%", "83.69%", "87.50%"],
        correct: ["83.69%"],
      },
      {
        match: "5.2. What is the interval estimate",
        title: "5.2. What is the interval estimate for the mean age of customers with serious delinquency? Use the 90% bootstrap percentile interval from the assignment.",
        options: [
          "52.59 – 52.86",
          "45.71 – 46.13",
          "45.68 – 46.17",
          "52.56 – 52.88",
        ],
        correct: ["45.71 – 46.13"],
      },
      {
        match: "5.3. Which value of parameter C",
        title: "5.3. Which value of parameter C gives the highest mean validation ROC AUC for logistic regression?",
        options: ["0.0001", "0.001", "0.01", "0.1", "1", "10"],
        correct: ["10"],
      },
      {
        match: "5.4. Can we consider the best model stable",
        title: "5.4. Can we consider the best model stable, meaning the standard deviation of validation ROC AUC across folds is below 0.005?",
        options: ["Yes", "No"],
        correct: ["Yes"],
      },
      {
        match: "5.5. What is the most important feature",
        title: "5.5. What is the most important feature by absolute coefficient after refitting logistic regression on standardized features at the selected C?",
        options: [
          "age",
          "NumberOfTime30-59DaysPastDueNotWorse",
          "DebtRatio",
          "NumberOfTimes90DaysLate",
          "NumberOfTime60-89DaysPastDueNotWorse",
          "MonthlyIncome",
          "NumberOfDependents",
        ],
        correct: ["NumberOfTime30-59DaysPastDueNotWorse"],
      },
      {
        match: "5.6. What is the DebtRatio",
        title: "5.6. What is the DebtRatio entry in the softmax of the signed coefficients of the standardized logistic regression, rounded to two decimals?",
        options: ["0.38", "-0.02", "0.02", "0.24"],
        correct: ["0.02"],
      },
      {
        match: "5.7. You'll have two estimates",
        title: "5.7. You'll have two estimates of the odds of serious delinquency. What is the ratio of the odds after increasing age by 20 years to the original odds, holding the other features fixed?",
        options: ["-0.01", "0.55", "8.32", "0.66"],
        correct: ["0.55"],
      },
      {
        match: "5.8. How much higher",
        title: "5.8. How much higher is the best random forest's mean validation ROC AUC than the best logistic regression's? Select the closest answer.",
        options: ["0.05", "0.04", "0.03", "0.02"],
        correct: ["0.05"],
      },
      {
        match: "5.9. What feature has the weakest influence",
        title: "5.9. What feature has the weakest influence according to the best random forest's impurity-based feature importances?",
        options: [
          "age",
          "NumberOfTime30-59DaysPastDueNotWorse",
          "DebtRatio",
          "NumberOfTimes90DaysLate",
          "NumberOfTime60-89DaysPastDueNotWorse",
          "MonthlyIncome",
          "NumberOfDependents",
        ],
        correct: ["NumberOfDependents"],
      },
      {
        match: "5.10. What is the most important advantage",
        title: "5.10. What is the most important advantage of logistic regression over a random forest when explaining how each feature affects the predicted log odds?",
        options: [
          "Shorter fitting time",
          "Fewer hyperparameters to tune",
          "Feature interpretability",
          "A linear decision boundary",
        ],
        correct: ["Feature interpretability"],
      },
      {
        match: "5.11. What",
        title: "5.11. What is the best mean validation ROC AUC for bagging with logistic regression as the base estimator? Round the percentage to two decimal places.",
        options: ["80.59%", "80.12%", "79.62%", "76.50%"],
        correct: ["80.59%"],
      },
      {
        match: "5.12. Give the interpretation",
        title: "5.12. Give the interpretation of the bagging parameters. What benefit can varying the features and observations across estimators provide?",
        options: [
          "Using as few features as possible is always best",
          "Smaller samples always produce more accurate models",
          "Less correlation between single models",
          "Using more features always improves the ensemble",
        ],
        correct: ["Less correlation between single models"],
      },
    ],
  },
  {
    name: "Assignment 07 (Unsupervised Learning)",
    formId: "1wBf5UoRndv6PpzIwYnM9f0ysoGa4Yqcqle-HBlBP5QQ",
    questions: [
      {
        match: "1. What is the minimum number of principal components",
        options: ["56", "65", "66", "193"],
        correct: ["65"],
      },
      {
        match: "2. What percentage of the variance",
        options: ["45", "51", "56", "61"],
        correct: ["51"],
      },
      {
        match: "3. If everything worked out correctly",
        title: "3. If everything worked out correctly, which broad groups of activities do you see in the first two principal components?",
        options: [
          "1 cluster: all 6 activities",
          "2 clusters: (walking, walking upstairs, walking downstairs) and (sitting, standing, lying down)",
          "3 clusters: (walking), (walking upstairs, walking downstairs) and (sitting, standing, lying down)",
          "6 clusters",
        ],
        correct: [
          "2 clusters: (walking, walking upstairs, walking downstairs) and (sitting, standing, lying down)",
        ],
      },
      {
        match: "4. Which activity",
        title: "4. Which activity has the highest fraction of its windows assigned to a single K-means cluster?",
        options: [
          "walking",
          "standing",
          "walking downstairs",
          "all three options are incorrect",
        ],
        correct: ["all three options are incorrect"],
      },
      {
        match: "5. How many clusters",
        title: "5. How many clusters does the elbow method suggest here (smallest D(k))?",
        options: ["1", "2", "3", "4"],
        correct: ["2"],
      },
      {
        // The original sixth question has no number; question 10 is numbered.
        match: "Select all correct statements.",
        title: "Select all correct statements. Use the adjusted Rand index (ARI) for the two six-cluster solutions.",
        type: "CHECKBOX",
        options: [
          "On these data, K-means has a lower ARI than agglomerative clustering.",
          "Renumbering clusters without changing their membership leaves ARI unchanged.",
          "For random partitions with fixed cluster sizes, ARI is zero on average.",
          "Identical partitions have an ARI of 0.",
        ],
        correct: [
          "On these data, K-means has a lower ARI than agglomerative clustering.",
          "Renumbering clusters without changing their membership leaves ARI unchanged.",
          "For random partitions with fixed cluster sizes, ARI is zero on average.",
        ],
      },
      {
        match: "7. Which value of the hyperparameter C",
        title: "7. Which value of the hyperparameter C gives the highest mean cross-validation accuracy for LinearSVC without PCA?",
        options: ["0.001", "0.01", "0.1", "1", "10"],
        correct: ["0.1"],
      },
      {
        match: "8. Which activity type",
        title: "8. Which activity type has the lowest test precision? Which has the lowest test recall?",
        options: [
          "precision – walking upstairs, recall – lying down",
          "precision – lying down, recall – sitting",
          "precision – walking, recall – walking",
          "precision – standing, recall – sitting",
        ],
        correct: ["precision – standing, recall – sitting"],
      },
      {
        match: "9. What is the difference",
        title: "9. What is the difference in best mean cross-validation accuracy between all 561 features and PCA? Round to the nearest percentage point.",
        options: ["0", "2", "4", "10", "20"],
        correct: ["4"],
      },
      {
        match: "10. Select all correct statements",
        title: "10. Select all correct statements about PCA and its effect on cross-validation accuracy in this exercise.",
        type: "CHECKBOX",
        options: [
          "Adding PCA reduced mean cross-validation accuracy by more than 10 percentage points.",
          "PCA is often faster than t-SNE for visualization, but t-SNE can reveal nonlinear structure that PCA misses.",
          "PCA forms linear combinations of the original features that can be hard to interpret.",
        ],
        correct: [
          "PCA is often faster than t-SNE for visualization, but t-SNE can reveal nonlinear structure that PCA misses.",
          "PCA forms linear combinations of the original features that can be hard to interpret.",
        ],
      },
    ],
  },
  {
    name: "Assignment 09 (Time Series)",
    formId: "1UYQ_WYSpsV3VSlZAzhSN_YXmyjV7YlTP8EYMg8M8SoM",
    questions: [
      {
        match: "1. What is the prediction",
        title: "1. What is the prediction from Prophet for the number of page views on January 20, 2016? Select the closest answer.",
        options: ["4947", "3428", "5229", "2744"],
        correct: ["3428"],
      },
      {
        match: "2. What is MAPE",
        title: "2. What is MAPE (in percent) for the last 30 days with Prophet? Select the closest answer.",
        options: ["34.58", "42.42", "5.39", "65.91"],
        correct: ["34.58"],
      },
      {
        match: "3. What is MAE",
        title: "3. What is MAE (in page views) for the last 30 days with Prophet? Select the closest answer.",
        options: ["355", "4007", "601", "903"],
        correct: ["601"],
      },
      {
        match: "4. Let's verify",
        title: "4. Let's verify whether the augmented Dickey–Fuller test rejects the unit-root null at the 5% level for the daily training series after interpolation (before differencing). What is the conclusion and p-value?",
        options: [
          "Reject the unit-root null, p = 0.102",
          "Fail to reject the unit-root null, p = 0.102",
          "Reject the unit-root null, p = 0.001",
          "Fail to reject the unit-root null, p = 0.001",
        ],
        correct: ["Fail to reject the unit-root null, p = 0.102"],
      },
      {
        match: "5. What parameters",
        title: "5. What parameters give the lowest AIC among the four listed SARIMAX models on the Box–Cox transformed training series? Use the fitting procedure in the assignment.",
        options: [
          "D = 1, d = 0, Q = 0, q = 2, P = 3, p = 1",
          "D = 2, d = 1, Q = 1, q = 2, P = 3, p = 1",
          "D = 1, d = 1, Q = 1, q = 2, P = 3, p = 1",
          "D = 0, d = 0, Q = 0, q = 2, P = 3, p = 1",
        ],
        correct: ["D = 1, d = 0, Q = 0, q = 2, P = 3, p = 1"],
      },
    ],
  },
];

function previewForms1To4() {
  syncForms_(FORM_SPECS.slice(0, 4), true);
}

function updateForms1To4() {
  syncForms_(FORM_SPECS.slice(0, 4), false);
}

function previewForms5To10() {
  syncForms_(FORM_SPECS.slice(4), true);
}

function updateForms5To10() {
  syncForms_(FORM_SPECS.slice(4), false);
}

function updateAllForms() {
  syncForms_(FORM_SPECS, false);
}

// Google Forms titles sometimes contain nonbreaking spaces or curly quotes.
function normalizeTitle_(title) {
  return title.replace(/\s+/g, " ").replace(/[‘’]/g, "'").trim().toLowerCase();
}

function syncForms_(specs, preview) {
  for (const spec of specs) {
    Logger.log(`=== ${preview ? "Preview" : "Update"}: ${spec.name} ===`);
    const form = FormApp.openById(spec.formId);
    const items = form.getItems();
    const used = new Set();
    const changes = [];

    // Validate the whole quiz before changing any of its items.
    for (const q of spec.questions) {
      const needle = normalizeTitle_(q.match);
      const matches = items.filter((item) => normalizeTitle_(item.getTitle()).startsWith(needle));
      if (matches.length !== 1 || used.has(matches[0])) {
        Logger.log(`  [SKIP] Expected one unused item for "${q.match}"; found ${matches.length}.`);
        continue;
      }

      const item = matches[0];
      used.add(item);
      const type = item.getType();
      const checkbox = type === FormApp.ItemType.CHECKBOX;
      if ((!checkbox && type !== FormApp.ItemType.MULTIPLE_CHOICE) ||
          checkbox !== (q.type === "CHECKBOX") ||
          (!checkbox && q.correct.length !== 1)) {
        Logger.log(`  [SKIP] Unexpected item type ${type} for "${q.match}".`);
        continue;
      }
      if (new Set(q.options).size !== q.options.length ||
          !q.correct.length || q.correct.length >= q.options.length ||
          !q.correct.every((answer) => q.options.includes(answer)) ||
          (q.title && !normalizeTitle_(q.title).startsWith(needle))) {
        Logger.log(`  [SKIP] Invalid options, answer key or replacement title for "${q.match}".`);
        continue;
      }
      const question = checkbox ? item.asCheckboxItem() : item.asMultipleChoiceItem();
      changes.push({ question, q });
    }

    if (changes.length !== spec.questions.length) {
      Logger.log(`  [SKIP] Incomplete match for ${spec.name}; no edits made to this form.`);
      continue;
    }
    for (const { question, q } of changes) {
      const title = q.title || question.getTitle();
      if (preview) {
        Logger.log(`  [PREVIEW] ${title}\nOptions: ${q.options.join(" | ")}\nCorrect: ${q.correct.join(" | ")}`);
        continue;
      }
      question.setChoices(
        q.options.map((opt) => question.createChoice(opt, q.correct.includes(opt)))
      );
      if (q.title && question.getTitle() !== q.title) question.setTitle(q.title);
      Logger.log(`  [OK] ${title}`);
    }
  }
}
