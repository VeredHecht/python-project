from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RANDOM_STATE, TEST_SIZE
from .data_io import load_data
from .preprocessing import clean_sleep_duration, split_X_y, build_preprocess_pipeline
from .modeling import build_model
from .evaluation import evaluate_auc, report, find_high_risk_exceptions
from .logging_utils import get_logger

logger = get_logger(__name__)


def run():
    logger.info("Starting analysis")

    # 1) Load raw data
    df = load_data(DATA_PATH)
    
    # 2) Clean Sleep Duration 
    df = clean_sleep_duration(df, col="Sleep Duration")

    # 3) Split into features and target
    X, y = split_X_y(df)

    # 4) Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 5) Build preprocessing based on training data columns/types
    preprocess = build_preprocess_pipeline(X_train)
    model = build_model(preprocess)

    logger.info("Training model")
    model.fit(X_train, y_train)

    logger.info("Evaluating model")
    evaluate_auc(model, X_test, y_test)
    report(model, X_test, y_test)

    # 6) Find high-risk exceptions (based on full original df + model predictions on X)
    high_risk = find_high_risk_exceptions(df, model, X)
    logger.info("Top high-risk cases:")
    logger.info(high_risk.head().to_string())


if __name__ == "__main__":
    run()
