
import pandas as pd
import joblib
from pathlib import Path

# Locate model relative to this Python file
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "Models" / "fraud_detection_rf.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

bundle = joblib.load(MODEL_PATH)


def predict_transaction(transaction):

    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_names = bundle["feature_names"]

    allowed_types = [
        "CASH_IN", "CASH_OUT", "DEBIT",
        "PAYMENT", "TRANSFER"
    ]

    transaction_type = transaction["type"].upper()

    if transaction_type not in allowed_types:
        raise ValueError("Invalid transaction type")

    error_balance_orig = (
        transaction["oldbalanceOrg"]
        - transaction["amount"]
        - transaction["newbalanceOrig"]
    )

    error_balance_dest = (
        transaction["oldbalanceDest"]
        + transaction["amount"]
        - transaction["newbalanceDest"]
    )

    features = {
        "step": transaction["step"],
        "amount": transaction["amount"],
        "oldbalanceOrg": transaction["oldbalanceOrg"],
        "newbalanceOrig": transaction["newbalanceOrig"],
        "oldbalanceDest": transaction["oldbalanceDest"],
        "newbalanceDest": transaction["newbalanceDest"],
        "errorBalanceOrig": error_balance_orig,
        "errorBalanceDest": error_balance_dest
    }

    for t in allowed_types:
        features[f"type_{t}"] = int(transaction_type == t)

    input_df = pd.DataFrame(
        [[features[col] for col in feature_names]],
        columns=feature_names
    )

    fraud_index = list(model.classes_).index(1)

    probability = model.predict_proba(input_df)[0, fraud_index]

    ml_flag = probability >= threshold

    rule_flag = (
        abs(transaction["oldbalanceOrg"] - transaction["amount"]) < 1e-6
        and abs(transaction["newbalanceOrig"]) < 1e-6
        and abs(error_balance_orig) < 1e-6
        and transaction_type in ["TRANSFER", "CASH_OUT"]
    )

    fraud_flag = ml_flag or rule_flag

    return {
        "fraud_probability": float(probability),
        "ml_flag": bool(ml_flag),
        "rule_flag": bool(rule_flag),
        "fraud_flag": bool(fraud_flag),
        "risk_status": "FRAUD ALERT" if fraud_flag else "LOW RISK"
    }
