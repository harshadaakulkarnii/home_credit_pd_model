# Home Credit PD Model and Scorecard

A probability of default (PD) model and credit scorecard built in Python on the Home Credit Default Risk dataset.

## Objective
Predict which borrowers are likely to have payment difficulties, and turn the model into a credit score with an approve/reject cut-off.

## Data
- Source: Kaggle, *Home Credit Default Risk*, file `application_train.csv` 
- 307,511 loans, 122 columns
- Target: `TARGET` = 1 means the borrower had payment difficulties (24,825 borrowers), 0 means not
- Default rate: 8.07% (imbalanced)
- Default is defined as `TARGET` = 1, as supplied by Home Credit

## Method
1. **Cleaning**
   - Dropped 17 columns with more than 60% missing values (too sparse to bin reliably)
   - Replaced the error code 365243 in `DAYS_EMPLOYED` with missing
   - Converted day counts to years (`AGE_YEARS`, `YEARS_EMPLOYED`)
2. **Train/test split:** 80/20, stratified on `TARGET`. All binning, WoE and model fitting use the training set only.
3. **Fine classing and information value (IV):** 10 quantile bins per variable, missing values in their own bin
4. **Variable selection**
   - Kept variables with IV between 0.02 and 0.5
   - Kept one version of each `_AVG` / `_MEDI` / `_MODE` triplicate
   - For correlated pairs (correlation above 0.7), kept the variable with the higher IV
5. **Coarse classing:** 5 quantile bins per variable, checked that WoE moves in one direction, merged bins where it did not, and dropped two weak or non-monotonic variables (`REGION_POPULATION_RELATIVE`, `NONLIVINGAREA_AVG`)
6. **Model:** logistic regression on WoE-transformed variables. Removed one wrong-sign variable (`AGE_YEARS`, which overlaps with `YEARS_EMPLOYED`) and two near-zero ones (`BASEMENTAREA_AVG`, `ENTRANCES_AVG`) and refit. Final model: 12 variables, all coefficients negative.
7. **Scorecard:** 600 points at 50:1 good-to-bad odds, with 20 points doubling the odds
8. **Stability:** Population Stability Index (PSI) between train and test scores

## Results (test set)

| Metric | Value |
|---|---|
| AUC | 0.726 |
| Gini | 0.452 |
| KS | 0.338 |
| PSI (train vs test) | 0.0003 |

Train AUC is 0.724, so there is no sign of overfitting.

**Most important variables:** the three external credit scores (`EXT_SOURCE_3`, `EXT_SOURCE_2`, `EXT_SOURCE_1`) carry most of the predictive power, followed by employment length and the region rating.

**Cut-off analysis (test set, overall default rate 8.07%)**

| Cut-off score | Applicants approved | Default rate among approved |
|---|---|---|
| 533 | 90% | 6.31% |
| 544 | 80% | 5.35% |
| **552** | **70%** | **4.56%** |
| 560 | 60% | 3.95% |
| 566 | 50% | 3.41% |

A cut-off of 552 approves 70% of applicants and lowers the default rate from 8.07% to 4.56%. A stricter cut-off lowers defaults further but rejects more good customers.

![ROC curve](roc_curve.png)
![Information value by variable](iv_by_variable.png)
![Score distribution](score_distribution.png)


---

## SQL-Based Credit Risk Analysis

In addition to Python-based PD modelling, SQL was used to examine loan application patterns and compare default rates across different loan contract types.

### Analyses Performed

**1. Dataset Overview**

- Retrieved the total number of loan applications using `COUNT()`.
- Analysed 307,511 loan application records.

**2. Loan Type vs Default Rate**

Used SQL aggregation and grouping to compare loan volumes and default rates across different contract types.

| Loan Type | Number of Applications | Default Rate |
|---|---:|---:|
| Cash Loans | 278,232 | 8.35% |
| Revolving Loans | 29,279 | 5.48% |

### Key Findings

- Cash loans represent the majority of loan applications.
- Cash loans have a higher observed default rate of 8.35%, compared to 5.48% for revolving loans.
- The difference in default rates highlights the potential relevance of loan contract type in credit risk assessment.

### SQL Concepts Used

- SELECT statements
- COUNT()
- GROUP BY
- Aggregate functions
- AVG()
- ROUND()

**Tools:** SQL, SQLite, Python (Pandas)

