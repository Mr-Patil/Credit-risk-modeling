# Credit Risk Modeling

Predicting which loan applicants will default, and comparing an interpretable scorecard-style model with a gradient-boosted one.

## Business problem
Lenders need to approve good borrowers and decline risky ones. Missing a defaulter costs far more than turning away a safe applicant, so the model is judged on its ability to rank risk (AUC, KS, Gini) as well as on accuracy.

## Data
29,315 loans after cleaning (from 32,581 raw rows in `cr_loan2`), with applicant age, income, home ownership, employment length, loan intent, grade, amount, interest rate and credit history length. Target: `loan_status` (1 = default).

## Approach
1. Remove duplicates, impossible values and rows with no interest rate, then explore the data
2. Stratified split: 70% training, 15% validation, 15% test
3. Feature screening with VIF and Information Value, on training data only
4. Logistic regression and XGBoost, with scaling and one-hot encoding inside each pipeline
5. Decision thresholds tuned on the validation set
6. Final comparison on the untouched test set: AUC, KS, Gini and accuracy, plus feature importance and PSI

## Results
Measured on 4,398 held-out loans:

| Model | AUC | KS | Gini | Defaulters caught |
|---|---|---|---|---|
| Logistic regression | 0.87 | 0.61 | 0.73 | 74% |
| **XGBoost** | **0.95** | **0.75** | **0.89** | **85%** |

XGBoost separates defaulters from non-defaulters much better. The strongest predictors are income, home ownership, loan size relative to income, and interest rate.

**Limits:** loan grade and interest rate are set by the lender after its own assessment. Without them the XGBoost AUC is 0.90. The data has no dates, so the models are untested on later loans, and they have not been checked for fairness.

## Files
- `Credit_Risk_modelling_ 2.ipynb`: full analysis and models
- `cr_loan2.csv.xls`: raw data used by the notebook (a CSV file despite the `.xls` ending)
- `cr_loan_nout_nmiss.csv.xls`, `cr_loan_w2.csv.xls`: earlier cleaned and one-hot encoded versions, not used by the notebook
- `Summary CREDITRISK .docx`: findings
- `requirements.txt`: Python packages

## How to run
```
pip install -r requirements.txt
jupyter notebook "Credit_Risk_modelling_ 2.ipynb"
```

## Tools
Python, pandas, scikit-learn, XGBoost, statsmodels, matplotlib, seaborn
