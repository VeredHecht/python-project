from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from .logging_utils import get_logger

logger = get_logger(__name__)


def build_model(preprocess) -> Pipeline:
    """
    Build the final model pipeline: preprocessing + logistic regression classifier.
    """
    clf = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
    )

    model = Pipeline(steps=[
        ("preprocess", preprocess),
        ("clf", clf),
    ])

    return model
