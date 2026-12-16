"""
Robustness checks for credit_risk_model.py
------------------------------------------
Four questions about the main model:
  1. Does a plain logistic regression do almost as well?
  2. How much of the AUC comes from pricing variables? The interest rate may
     already reflect the lender's view of the applicant's risk.
  3. Are the predicted probabilities calibrated?
  4. Does calibration change the expected-profit example?

Needs Loan.csv in the same folder (see README).
"""

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Loan.csv").drop(columns=["ApplicationDate"], errors="ignore")
y = df["LoanApproved"]
X = pd.get_dummies(df.drop(columns=["LoanApproved", "RiskScore"]), drop_first=True)

# Interest rates, plus the two variables computed from the loan payment
PRICING = ["InterestRate", "BaseInterestRate", "MonthlyLoanPayment", "TotalDebtToIncomeRatio"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


def random_forest():
    # Best parameters from the grid search in credit_risk_model.py
    return RandomForestClassifier(
        n_estimators=200, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1
    )


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


rows = []


def evaluate(name, model, drop=()):
    cols = [c for c in X.columns if c not in drop]
    model.fit(X_train[cols], y_train)
    p = model.predict_proba(X_test[cols])[:, 1]
    auc = roc_auc_score(y_test, p)
    rows.append({
        "Model": name,
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "Brier score": brier_score_loss(y_test, p),
        "Mean predicted": p.mean(),
    })
    return p


evaluate("Logistic regression", logistic())
p_main = evaluate("Random Forest", random_forest())
evaluate("Random Forest, no interest rates", random_forest(), PRICING[:2])
evaluate("Random Forest, no pricing variables", random_forest(), PRICING)
evaluate("Logistic regression, no pricing variables", logistic(), PRICING)
p_calibrated = evaluate("Random Forest, calibrated",
                        CalibratedClassifierCV(random_forest(), method="isotonic", cv=5))

print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"\nActual approval rate in the test set: {y_test.mean():.4f}")
print("A calibrated model has a mean prediction close to this rate and a lower Brier score.")

# Expected-profit example from credit_risk_model.py (first 100 test applications)
amount = X_test["LoanAmount"].values[:100]
rate = X_test["InterestRate"].values[:100]
for name, p in [("main model", p_main[:100]), ("calibrated", p_calibrated[:100])]:
    profit = p * amount * rate - (1 - p) * amount
    chosen = profit > 0
    print(f"Expected profit, {name}: {chosen.sum()} loans, "
          f"{amount[chosen].sum():,.0f} EUR lent, {profit[chosen].sum():,.0f} EUR")
