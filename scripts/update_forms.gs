/**
 * Google Apps Script to synchronize mlcourse.ai demo assignment Google Forms
 * with verified answer options from executing the solution notebooks.
 *
 * Usage:
 *   1. Open https://script.google.com and create a new project.
 *   2. Paste this file's contents and run `updateAllForms()`.
 *   3. Review execution logs for updated items and any manual follow-ups.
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
        match: "How many men and women",
        options: ["21790 men and 10771 women"],
        correct: ["21790 men and 10771 women"],
      },
      {
        match: "average age",
        options: ["36.86"],
        correct: ["36.86"],
      },
      {
        match: "percentage of German citizens",
        options: ["0.42%"],
        correct: ["0.42%"],
      },
      {
        match: "mean and standard deviation of age",
        options: [">50K: 44 +- 10.5 years; <=50K: 37 +- 14.0 years"],
        correct: [">50K: 44 +- 10.5 years; <=50K: 37 +- 14.0 years"],
      },
      {
        match: "at least higher education",
        options: ["Yes", "No"],
        correct: ["No"],
      },
      {
        match: "maximum age of men of",
        options: ["82"],
        correct: ["82"],
      },
      {
        match: "married or single men",
        options: ["Married men", "Single men"],
        correct: ["Married men"],
      },
      {
        match: "maximum number of hours",
        options: ["99 hours/week, 85 people, 29% earn >50K"],
        correct: ["99 hours/week, 85 people, 29% earn >50K"],
      },
      {
        match: "Japan",
        options: ["<=50K: 41.00, >50K: 47.96"],
        correct: ["<=50K: 41.00, >50K: 47.96"],
      },
    ],
  },
  {
    name: "Assignment 02 (Cardiovascular Disease Data)",
    formId: "13cE_tSIb6hsScQvvWUJeu1MEHE5L6vnxQUbDYpXsf24",
    questions: [
      {
        match: "How many men and women are present",
        options: [
          "45530 women and 24470 men",
          "45530 men and 24470 women",
          "45470 women and 24530 men",
          "45470 men and 24530 women",
        ],
        correct: ["45530 women and 24470 men"],
      },
      {
        match: "Who more often report consuming alcohol",
        options: ["women", "men"],
        correct: ["men"],
      },
      {
        match: "rounded difference between the percentages of smokers",
        options: ["4", "16", "20", "24"],
        correct: ["20"],
      },
      {
        match: "rounded difference between median values of age",
        options: ["5", "10", "15", "20"],
        correct: ["20"],
      },
      {
        match: "ratio of these two fractions",
        options: ["1", "2", "3", "4"],
        correct: ["3"],
      },
      {
        match: "Choose the correct statements",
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
        match: "What percent of the original data",
        options: ["8", "9", "10", "11"],
        correct: ["10"],
      },
      {
        match: "strongest Pearson's correlation with the gender",
        options: [
          "Cardio, Cholesterol",
          "Height, Smoke",
          "Smoke, Alco",
          "Height, Weight",
        ],
        correct: ["Height, Smoke"],
      },
      {
        match: "strongest Spearman rank correlation",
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
        match: "Why do these features have strong rank correlation",
        options: [
          "Inaccuracies in the data (data acquisition errors).",
          "Relation is wrong, these features should not be related.",
          "Nature of the data.",
        ],
        correct: ["Nature of the data."],
      },
      {
        match: "smallest age at which the number of people with CVD",
        options: ["44", "55", "64", "70"],
        correct: ["55"],
      },
    ],
  },
  {
    name: "Assignment 03 (Decision Trees)",
    formId: "1wfWYYoqXTkZNOPy1wpewACXaj2MZjBdLOL58htGWYBA",
    questions: [
      { match: "entropy S0", options: ["0.985"], correct: ["0.985"] },
      {
        match: "Looks_handsome",
        options: ["S1 = 0.811, S2 = 0.918, IG = 0.128"],
        correct: ["S1 = 0.811, S2 = 0.918, IG = 0.128"],
      },
      { match: "balls_left", options: ["0.961"], correct: ["0.961"] },
      { match: "fair die", options: ["2.585"], correct: ["2.585"] },
      {
        match: "information gain from splitting",
        options: ["0.161"],
        correct: ["0.161"],
      },
      {
        match: "maximum tree depth of 3",
        options: ["0.845"],
        correct: ["0.845"],
      },
      {
        match: "maximum depth of 9",
        options: ["0.858"],
        correct: ["0.858"],
      },
    ],
  },
  {
    name: "Assignment 04 (Wine Regression)",
    formId: "1aHyK58W6oQmNaqEfvpLTpo6Cb0-ntnvJ18rZcvclkvw",
    questions: [
      {
        match: "linear regression",
        options: ["train: 0.558, test: 0.584"],
        correct: ["train: 0.558, test: 0.584"],
      },
      {
        match: "most influential on wine quality",
        options: ["density"],
        correct: ["density"],
      },
      {
        match: "least informative",
        options: ["citric acid"],
        correct: ["citric acid"],
      },
      {
        match: "tuned LASSO",
        options: ["train: 0.558, test: 0.583"],
        correct: ["train: 0.558, test: 0.583"],
      },
      {
        match: "RF model on the training set",
        options: ["train: 0.053, cv: 0.414, test: 0.372"],
        correct: ["train: 0.053, cv: 0.414, test: 0.372"],
      },
      {
        match: "tuned RF model",
        options: ["cv: 0.398, test: 0.366"],
        correct: ["cv: 0.398, test: 0.366"],
      },
      {
        match: "most important feature",
        options: ["alcohol"],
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

function updateAllForms() {
  for (const spec of FORM_SPECS) {
    Logger.log(`=== Updating ${spec.name} (${spec.formId}) ===`);
    const form = FormApp.openById(spec.formId);
    const items = form.getItems();

    for (const q of spec.questions) {
      const needle = q.match.toLowerCase();
      const item = items.find((it) =>
        it.getTitle().toLowerCase().includes(needle)
      );
      if (!item) {
        Logger.log(`  [MISS] No item matching: "${q.match}"`);
        continue;
      }

      const itemType = item.getType();
      if (itemType === FormApp.ItemType.CHECKBOX) {
        const cb = item.asCheckboxItem();
        cb.setChoices(
          q.options.map((opt) => cb.createChoice(opt, q.correct.includes(opt)))
        );
        Logger.log(`  [OK-CB] Updated "${item.getTitle()}"`);
      } else if (itemType === FormApp.ItemType.MULTIPLE_CHOICE) {
        if (q.correct.length > 1) {
          Logger.log(
            `  [SKIP] "${item.getTitle()}" is MULTIPLE_CHOICE but has ${q.correct.length} correct answers (change item type to Checkbox in Google Forms)`
          );
          continue;
        }
        const mc = item.asMultipleChoiceItem();
        mc.setChoices(
          q.options.map((opt) => mc.createChoice(opt, q.correct.includes(opt)))
        );
        Logger.log(`  [OK-MC] Updated "${item.getTitle()}"`);
      } else {
        Logger.log(
          `  [SKIP] Item "${item.getTitle()}" has unsupported type ${itemType}`
        );
      }
    }
  }
}
