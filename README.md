# Credit Risk Modeling

Predicting which loan applicants will default, and comparing an interpretable scorecard-style model with a gradient-boosted one.

## Business problem
Lenders need to approve good borrowers and decline risky ones. Missing a defaulter costs far more than turning away a safe applicant, so the model is judged on its ability to rank risk (AUC, KS, Gini) as well as on accuracy.

## Data
29,461 loan applications after cleaning (`cr_loan_nout_nmiss`), with applicant age, income, home ownership, employment length, loan intent, grade, amount, interest rate and credit history length. Target: `loan_status` (1 = default).

## Approach
1. Exploratory analysis and outlier and missing-value treatment
2. One-hot encoding and train/test split
3. Logistic regression with a tuned probability threshold
4. XGBoost classifier
5. Comparison on AUC, KS statistic and Gini coefficient

## Results
| Model | AUC | KS | Gini |
|---|---|---|---|
| Logistic regression | 0.82 | 0.49 | 0.65 |
| **XGBoost** | **0.93** | **0.73** | **0.87** |

XGBoost separates defaulters from non-defaulters much better. A written summary of the findings is in `Summary CREDITRISK .docx`.

## Files
- `Credit_Risk_modelling_ 2.ipynb`: full analysis and models
- `cr_loan*.csv.xls`: raw and cleaned datasets
- `Summary CREDITRISK .docx`: findings

## Tools
Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn
