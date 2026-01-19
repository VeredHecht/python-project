import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report

from .logging_utils import get_logger
from .config import HIGH_RISK_THRESHOLD

logger = get_logger(__name__)


def evaluate_auc(model, X_test, y_test) -> float:
    """
    Evaluate model performance using ROC-AUC.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    logger.info(f"Test ROC-AUC: {auc:.3f}")
    return auc


def report(model, X_test, y_test):
    """
    Print classification report.
    """
    y_pred = model.predict(X_test)
    logger.info("Classification report:\n" + classification_report(y_test, y_pred))


def find_high_risk_exceptions(df: pd.DataFrame, model, X: pd.DataFrame):
    """
    Identify individuals without depression but with high predicted risk.
    """
    y_proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["predicted_risk"] = y_proba

    high_risk = out[
        (out["Depression"] == 0) &
        (out["predicted_risk"] >= HIGH_RISK_THRESHOLD)
    ]

    logger.info(f"High-risk non-depressed individuals: {len(high_risk)}")
    return high_risk
