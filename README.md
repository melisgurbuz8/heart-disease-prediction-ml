# Predicting Self-Reported Heart Disease from Health Survey Data

This is a group project I completed with three teammates for BA810 (Supervised Machine Learning) at Boston University.

My teammates and I used the CDC's 2025 Behavioral Risk Factor Surveillance System (BRFSS) to test how well survey answers can identify adults who report a past heart attack or coronary heart disease. We also looked at which groups a model built on those answers tends to miss.

**My role:** I led the exploratory data analysis and the demographic research question, and built the k-nearest neighbors model. [More below](#my-role-and-team).

Slides: [presentation (PDF)](presentation/BA810_Heart_Disease_Team2.pdf)

## Data

- **Source:** [CDC 2025 BRFSS](https://www.cdc.gov/brfss/annual_data/annual_2025.html), a national telephone survey of adults on health conditions, behaviors and access to care
- **Size:** 356,158 respondents, 283 variables
- **Target:** `_MICHD`, whether the respondent was ever told they had coronary heart disease or a myocardial infarction (about 9% positive)

The raw file (about 340 MB as CSV) is not included in this repository. The notebook downloads it at runtime, and it is also available from the CDC page above in SAS XPT format.

## Approach

1. **Cleaning.** Removed the two diagnosis questions that leak the target (`CVDINFR4`, `CVDCRHD4`), interview metadata, sampling weights and duplicate encodings. Recoded "don't know" and "refused" answers as missing and applied the survey's skip-logic rules. Dropped columns with more than 70% missing values, using the training set only to set the cutoff. This left 49 predictors.
2. **Split.** 80/20 stratified train-test split. The 70,429-respondent test set was used once, at the end.
3. **Preprocessing.** A scikit-learn `ColumnTransformer` with median or most-frequent imputation, scaling for numeric fields and one-hot encoding for categorical fields, fitted inside each pipeline.
4. **Feature selection.** Compared SelectKBest and L1-regularized logistic regression against the full feature set. Neither improved average precision, so all 49 predictors were kept.
5. **Model comparison.** Logistic regression, k-nearest neighbors, decision tree, random forest and gradient boosting, each tuned with nested cross-validation (5 outer folds, 3 inner folds). Balanced class weights were tested where supported. A logistic regression on age and sex alone served as a benchmark.
6. **Evaluation.** Average precision (AP) was the primary metric because of the class imbalance, with ROC AUC as a secondary metric. The classification cutoff was chosen from out-of-fold training predictions and then fixed for the test set.

## Results

Mean validation AP across the five outer folds:

| Model | AP |
| :--- | ---: |
| Gradient boosting | 0.3848 |
| Logistic regression | 0.3819 |
| Random forest | 0.3686 |
| Decision tree | 0.3390 |
| K-nearest neighbors | 0.3286 |
| Age and sex only | 0.2058 |
| Constant score (baseline) | 0.0900 |

![Average precision by model](images/model_comparison.png)

Gradient boosting was selected. On the held-out test set, with the cutoff fixed at 0.2046:

| Metric | Value |
| :--- | ---: |
| Average precision | 0.3829 |
| ROC AUC | 0.8581 |
| Recall | 54.5% (3,454 of 6,337 cases) |
| Precision | 34.7% (3,454 of 9,944 flagged) |

**Main findings**

- Using the full set of survey answers mattered more than the choice of model. Moving from age and sex to all 49 predictors raised AP by about 0.18, while the gap between the two best models was under 0.01.
- Among socioeconomic questions, education and employment together added the most (+0.0075 AP after income). The question on difficulty affording care added nothing once those were known.
- Errors were uneven by age. The model missed 81% of reported cases among adults aged 18 to 44, compared with 40% among adults 65 and older.

![Missed cases and false alarms by age group](images/errors_by_age.png)

## Limitations

- The outcome is a self-reported past diagnosis, so the model describes reported history and is not a forecast of future risk.
- Survey weights were not applied to modeling, so results describe the sample rather than the US adult population.
- Imputation and the removal of sparse columns may hide information, particularly from optional state modules.

## Repository Structure

```
├── heart_disease_prediction.ipynb   # Full analysis: cleaning, EDA, modeling, evaluation
├── images/                          # README charts
├── presentation/
│   ├── BA810_Heart_Disease_Team2.pdf
│   └── BA810_Heart_Disease_Team2.pptx
├── requirements.txt
└── README.md
```

## Running the Notebook

The notebook was developed in Google Colab. It also runs locally (the Colab-only import is skipped outside Colab):

```
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

## My Role and Team

I worked on this project with Ahan Nair, Jason Pham and Sophia Lee. We divided the analysis among the four of us, and each person reviewed another teammate's section.

I was responsible for:
- Exploratory data analysis and figures
- The demographic research question (RQ1), covering how reported heart disease varies by age, sex and race or ethnicity
- The k-nearest neighbors model
- Reviewing Sophia's data preparation and logistic regression

My teammates handled data cleaning and preprocessing (Sophia), the cross-validation framework and tree-based models (Ahan), and model selection, cutoff selection and the subgroup error analysis (Jason).
