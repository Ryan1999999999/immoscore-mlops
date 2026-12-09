import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

TARGET = "SalePrice"

with open("params.yaml") as f:
    params = yaml.safe_load(f)["split"]

df = pd.read_csv("data/processed/dataset.csv")
y = df[TARGET]
X = df.drop(columns=[TARGET])

y_bins = pd.qcut(y, q=params["n_bins"], labels=False)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["test_size"],
    stratify=y_bins,
    random_state=params["seed"],
)

os.makedirs("data/processed", exist_ok=True)
pd.concat([X_train, y_train], axis=1).to_csv("data/processed/train.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv("data/processed/test.csv", index=False)
print("Train :", X_train.shape, " | Test :", X_test.shape)