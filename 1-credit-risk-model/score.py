"""Score one loan application with the trained model.

Example:
  python score.py --age 28 --income 55000 --home RENT --emp-length 4 \
      --intent MEDICAL --amount 12000 --prior-default N --history-years 5
"""
import argparse

import joblib
import pandas as pd

from train import HERE, add_features, to_score


def main():
    a = argparse.ArgumentParser(description="Score one loan application")
    a.add_argument("--age", type=int, required=True)
    a.add_argument("--income", type=float, required=True, help="annual income")
    a.add_argument("--home", choices=["RENT", "OWN", "MORTGAGE", "OTHER"], required=True)
    a.add_argument("--emp-length", type=float, required=True, help="years in job")
    a.add_argument("--intent", required=True, choices=[
        "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"])
    a.add_argument("--amount", type=float, required=True, help="loan amount")
    a.add_argument("--prior-default", choices=["Y", "N"], required=True)
    a.add_argument("--history-years", type=float, required=True, help="credit history length")
    x = a.parse_args()
    if x.income <= 0 or x.amount <= 0:
        a.error("--income and --amount must be greater than 0")

    row = add_features(pd.DataFrame([{
        "person_age": x.age, "person_income": x.income, "person_home_ownership": x.home,
        "person_emp_length": x.emp_length, "loan_intent": x.intent, "loan_amnt": x.amount,
        "loan_percent_income": x.amount / x.income, "cb_person_default_on_file": x.prior_default,
        "cb_person_cred_hist_length": x.history_years,
    }]))
    p = joblib.load(HERE / "model.joblib").predict_proba(row)[0, 1]
    print(f"Default probability: {p:.1%}")
    print(f"Credit score:        {to_score(p):.0f}  (600 = 20:1 odds of repaying)")


if __name__ == "__main__":
    main()
