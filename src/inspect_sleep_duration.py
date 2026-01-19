from .data_io import load_data
from .config import DATA_PATH


# Load the raw dataset
df = load_data(DATA_PATH)

# Inspect all unique values in Sleep Duration
sleep_counts = df["Sleep Duration"].value_counts(dropna=False)

print("\n=== UNIQUE VALUES IN 'Sleep Duration' ===")
print(sleep_counts)
print("\nTotal unique values:", sleep_counts.shape[0])
print("\nRAW unique values (repr):")
for v in df["Sleep Duration"].dropna().unique():
    print(repr(v))

