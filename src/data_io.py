import pandas as pd
from .logging_utils import get_logger

logger = get_logger(__name__)

def load_data(path: str):
    logger.info(f"Loading data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded shape: {df.shape}")
    return df
