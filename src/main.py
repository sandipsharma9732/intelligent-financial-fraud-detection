
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal

# Project paths
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

sys.path.insert(0, str(SRC_DIR))

from predictor import predict_transaction

app = FastAPI(
    title="Intelligent Financial Fraud Detection API",
    description="Machine learning and rule-based transaction risk assessment",
    version="1.0.0"
)


class Transaction(BaseModel):
    step: int = Field(ge=0)
    type: Literal[
        "CASH_IN", "CASH_OUT", "DEBIT",
        "PAYMENT", "TRANSFER"
    ]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


@app.get("/")
def dashboard():
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Dashboard file not found"
        )

    return FileResponse(index_file)


@app.get("/api")
def home():
    return {
        "project": "Intelligent Financial Fraud Detection System",
        "status": "Running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(transaction: Transaction):
    try:
        result = predict_transaction(
            transaction.model_dump()
        )

        return {
            "transaction": transaction.model_dump(),
            "assessment": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )
