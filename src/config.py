from pathlib import Path

# Path to the project root directory (parent of src)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# # Absolute path to the project root directory (the parent directory of src)
DATA_PATH = PROJECT_ROOT / "student_depression_dataset(student_depression_dataset).csv"

TARGET_COL = "Depression"
ID_COL = "id"

RANDOM_STATE = 42
TEST_SIZE = 0.2

HIGH_RISK_THRESHOLD = 0.80
