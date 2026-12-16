# Loan Approval Scoring with Machine Learning

An academic project in Python: a Random Forest that scores loan applications, explains individual decisions with SHAP, checks approval rates by age group and illustrates a simple expected-profit rule for choosing loans.

*MSc Business Mathematics (NKUA & AUEB), course: Machine Learning & AI in Economics and Entrepreneurship.*

> **Scope.** The target is the *approval decision* in a *synthetic* dataset, not observed default. The model output is therefore an approval score, not a probability of default (PD).

## Data

- [Financial Risk for Loan Approval](https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval) (Kaggle, synthetic): 20,000 applications
- Target: `LoanApproved` (about 3 rejections for every approval)
- `RiskScore` removed to limit data leakage, because it is itself a risk assessment of the application
- One-hot encoding (33 → 44 features), 80/20 train/test split

## Method

| Step | Technique |
|---|---|
| Class imbalance | `class_weight='balanced'` |
| Tuning | `GridSearchCV`, 5-fold cross-validation, macro-F1 (best: 200 trees, max depth 20) |
| Evaluation | Confusion matrix, precision/recall, ROC–AUC |
| Explainability | Feature importance and a SHAP waterfall for one rejected applicant |
| Fairness | Disparate Impact Ratio by age group |
| Loan selection | Expected profit per loan, ranked by return, under a budget cap |

## Results (hold-out test set, 4,000 applications)

| Metric | Value |
|---|---|
| ROC–AUC | 0.98 |
| Accuracy | 92.2% (always predicting "reject" would give 74.6%) |
| Recall on approved applications | 88% (79% before class weighting and tuning) |
| Precision on approved applications | 82% |

![Confusion matrix](images/confusion_matrix.png)

An AUC of 0.98 is higher than I would expect on real lending data. The data is synthetic, and `InterestRate` may already reflect the applicant's risk, so I read this figure as an upper bound and not as evidence of production quality.

**Most important feature:** total debt-to-income ratio, followed by annual and monthly income.

### Why was this applicant rejected?

![SHAP waterfall](images/shap_rejected_applicant.png)

A high interest rate contributed most to the rejection, followed by the debt-to-income ratio. Income and a long credit history partly offset them. SHAP describes how the model reached its score. It does not show causes.

### Approval rates by age

| Group | Approval rate (model) |
|---|---|
| Age < 30 | 16.3% |
| Age ≥ 30 | 30.3% |
| **Disparate Impact Ratio** | **0.54** |

The ratio is well below the 0.80 rule of thumb, so the gap needs investigation. On its own it does not prove bias: income, experience and credit history also differ with age. The script compares the gap with the one already in the data.

### Expected-profit rule (illustration)

Out of 100 test applications, 15 had positive expected profit (€237,156 lent, €31,734 expected profit). The €1,000,000 budget was never reached, so it did not affect the choice of loans.

## Limitations

- **Not a PD model.** The approval probability stands in for the repayment probability.
- **Uncalibrated probabilities.** Balanced class weights push the approval probability up (the SHAP base value is 0.50, while about 25% of applications are approved). The expected profit is probably overstated.
- **Simplified profit.** One year of interest, LGD = 100%, no loan duration or amortization.
- **Possible remaining leakage** through `InterestRate` and the variables computed from it.
- **Synthetic data**, so the results show the method and not real performance.

## Next steps

- `robustness_checks.py` compares the model with a logistic regression, removes the pricing variables and checks calibration
- Repeat the exercise on data with observed defaults

## How to run

```bash
pip install -r requirements.txt
# download Loan.csv from Kaggle into this folder
python credit_risk_model.py
python robustness_checks.py
```

## Tools

Python · pandas · NumPy · scikit-learn · SHAP · matplotlib · seaborn
