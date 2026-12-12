import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load
raw = pd.read_csv("data/UCI_Credit_Card.csv")

# 2. Drop the ID column and rename columns to clean names
df = raw.drop(columns=["ID"]).rename(
    columns={"default.payment.next.month": "default", "PAY_0": "PAY_1"}
)
df.columns = [c.lower() for c in df.columns]
# pay_1 = September (most recent month) ... pay_6 = April
# bill_amt1/pay_amt1 = September ... bill_amt6/pay_amt6 = April

# 3. Quick checks
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Default rate:", df["default"].mean())

# 4. Fix undocumented category codes
df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})  # all become "others"
df["marriage"] = df["marriage"].replace({0: 3})                 # 0 becomes "others"

# 5. Save the cleaned data
df.to_csv("data/clean.csv", index=False)

# 6. Split ONCE, 80% train / 20% test, same class balance in both
train, test = train_test_split(
    df, test_size=0.2, stratify=df["default"], random_state=42
)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("Train:", train.shape, "Test:", test.shape)