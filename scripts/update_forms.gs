/**
 * Google Apps Script to synchronize mlcourse.ai demo assignment Google Forms
 * with verified answer options from executing the solution notebooks.
 *
 * Usage:
 *   1. Open https://script.google.com and create a new project.
 *   2. Paste this file and run previewForms1To4() to check the matches and keys.
 *   3. Review the logs, then run updateForms1To4() to apply only those four quizzes.
 *      updateAllForms() also updates the other assignments listed below.
 *
 * Assignments 01–04 use numbered title prefixes from the public forms. Keep
 * the complete option lists: setChoices replaces every existing choice.
 * Optional titles clarify the question and must still match on the next run.
 *
 * NOTE: Form edits require edit permission on each Google Form ID below.
 * Topic 07 could not be re-executed locally because `UCI HAR Dataset.zip`
 * is not checked into `data/large_files/`.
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
        options: ["alcohol", "residual sugar", "density", "volatile acidity"],
        correct: ["density"],
      },
      {
        match: "3. Which feature",
        options: ["fixed acidity", "citric acid", "total sulfur dioxide", "density"],
        correct: ["citric acid"],
      },
      {
        match: "4. What are mean squared errors of tuned LASSO",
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
        match: "5 jurors",
        options: ["70.00%", "83.20%", "83.70%", "87.50%"],
        correct: ["83.70%"],
      },
      {
        match: "interval estimate",
        options: [
          "52.59 – 52.86",
          "45.71 – 46.13",
          "45.68 – 46.17",
          "52.56 – 52.88",
        ],
        correct: ["45.71 – 46.13"],
      },
      {
        match: "parameter C is optimal",
        options: ["0.0001", "0.001", "0.01", "0.1", "1", "10"],
        correct: ["10"],
      },
      {
        match: "best model stable",
        options: ["Yes", "No"],
        correct: ["Yes"],
      },
      {
        match: "most important feature for the best logistic regression",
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
        match: "DebtRatio",
        options: ["0.38", "-0.02", "0.11", "0.24"],
        correct: ["0.11"],
      },
      {
        match: "adding 20 years",
        options: ["-0.01", "0.55", "8.32", "0.66"],
        correct: ["0.55"],
      },
      {
        match: "How much higher is the ROC AUC",
        options: ["0.05", "0.04", "0.03", "0.02"],
        correct: ["0.05"],
      },
      {
        match: "weakest impact in Random Forest",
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
        match: "most significant advantage",
        options: [
          "Spent less time for model fitting;",
          "Fewer variables to iterate;",
          "Feature interpretability;",
          "Linear properties of the algorithm.",
        ],
        correct: ["Feature interpretability;"],
      },
      {
        match: "best ROC AUC you achieve",
        options: ["80.75%", "80.12%", "79.62%", "76.50%"],
        correct: ["80.75%"],
      },
      {
        match: "Why are these values of max_features",
        options: [
          "For bagging it's important to use as few features as possible;",
          "Bagging works better on small samples;",
          "Less correlation between single models;",
          "The higher the number of features, the lower the loss of information.",
        ],
        correct: ["Less correlation between single models;"],
      },
    ],
  },
  {
    name: "Assignment 07 (Unsupervised Learning - not re-executed locally)",
    formId: "1wBf5UoRndv6PpzIwYnM9f0ysoGa4Yqcqle-HBlBP5QQ",
    questions: [
      {
        match: "minimum number of principal components",
        options: ["56", "65", "66", "193"],
        correct: ["65"],
      },
      {
        match: "first principal component",
        options: ["45", "51", "56", "61"],
        correct: ["51"],
      },
      {
        match: "What types of activity are included",
        options: [
          "1 cluster: all 6 activities",
          "2 clusters: (walking, walking upstairs, walking downstairs) and (sitting, standing, laying)",
          "3 clusters: (walking), (walking upstairs, walking downstairs) and (sitting, standing, laying)",
          "6 clusters",
        ],
        correct: [
          "2 clusters: (walking, walking upstairs, walking downstairs) and (sitting, standing, laying)",
        ],
      },
      {
        match: "Which activity is separated",
        options: [
          "walking",
          "standing",
          "walking downstairs",
          "all three options are incorrect",
        ],
        correct: ["all three options are incorrect"],
      },
      {
        match: "elbow method",
        options: ["1", "2", "3", "4"],
        correct: ["2"],
      },
      {
        match: "ARI",
        type: "CHECKBOX",
        options: [
          "According to ARI, KMeans handled clustering worse than Agglomerative Clustering",
          "For ARI, it does not matter which tags are assigned to the cluster, only the partitioning of instances into clusters matters",
          "In case of random partitioning into clusters, ARI will be close to zero",
        ],
        correct: [
          "According to ARI, KMeans handled clustering worse than Agglomerative Clustering",
          "For ARI, it does not matter which tags are assigned to the cluster, only the partitioning of instances into clusters matters",
          "In case of random partitioning into clusters, ARI will be close to zero",
        ],
      },
      {
        match: "hyperparameter C",
        options: ["0.001", "0.01", "0.1", "1", "10"],
        correct: ["0.1"],
      },
      {
        match: "worst detected by SVM",
        options: [
          "precision – going up the stairs, recall – laying",
          "precision – laying, recall – sitting",
          "precision – walking, recall – walking",
          "precision – standing, recall – sitting",
        ],
        correct: ["precision – standing, recall – sitting"],
      },
      {
        match: "difference between the best quality",
        options: ["quality is the same", "2%", "4%", "10%", "20%"],
        correct: ["4%"],
      },
      {
        match: "Principal component analysis in this case",
        type: "CHECKBOX",
        options: [
          "Principal component analysis in this case allowed us to reduce the model training time, while the quality (mean cross-validation accuracy) suffered greatly, by more than 10%",
          "PCA can be used to visualize data, but there are better methods for this task, for example, tSNE. However, PCA has lower computational complexity",
          "PCA builds linear combinations of initial features, and in some applications they might be poorly interpreted by humans",
        ],
        correct: [
          "PCA can be used to visualize data, but there are better methods for this task, for example, tSNE. However, PCA has lower computational complexity",
          "PCA builds linear combinations of initial features, and in some applications they might be poorly interpreted by humans",
        ],
      },
    ],
  },
  {
    name: "Assignment 09 (Time Series)",
    formId: "1UYQ_WYSpsV3VSlZAzhSN_YXmyjV7YlTP8EYMg8M8SoM",
    questions: [
      {
        match: "January 20",
        options: ["4947", "3426", "5229", "2744"],
        correct: ["3426"],
      },
      {
        match: "MAPE",
        options: ["34.5", "42.42", "5.39", "65.91"],
        correct: ["34.5"],
      },
      {
        match: "MAE",
        options: ["355", "4007", "600", "903"],
        correct: ["600"],
      },
      {
        match: "Dickey-Fuller",
        options: [
          "Series is stationary, p_value = 0.107",
          "Series is not stationary, p_value = 0.107",
          "Series is stationary, p_value = 0.001",
          "Series is not stationary, p_value = 0.001",
        ],
        correct: ["Series is not stationary, p_value = 0.107"],
      },
      {
        match: "SARIMAX",
        options: [
          "D = 1, d = 0, Q = 0, q = 2, P = 3, p = 1",
          "D = 2, d = 1, Q = 1, q = 2, P = 3, p = 1",
          "D = 1, d = 1, Q = 1, q = 2, P = 3, p = 1",
          "D = 0, d = 0, Q = 0, q = 2, P = 3, p = 1",
        ],
        correct: ["D = 2, d = 1, Q = 1, q = 2, P = 3, p = 1"],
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
      const numbered = /^\d+\./.test(needle);
      const matches = items.filter((item) => {
        const title = normalizeTitle_(item.getTitle());
        // Later assignments still use unnumbered fragments.
        return numbered ? title.startsWith(needle) : title.includes(needle);
      });
      if (matches.length !== 1 || used.has(matches[0])) {
        Logger.log(`  [SKIP] Expected one unused item for "${q.match}"; found ${matches.length}.`);
        continue;
      }

      const item = matches[0];
      used.add(item);
      const type = item.getType();
      const checkbox = type === FormApp.ItemType.CHECKBOX;
      if ((!checkbox && type !== FormApp.ItemType.MULTIPLE_CHOICE) ||
          (numbered && checkbox !== (q.type === "CHECKBOX")) ||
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
