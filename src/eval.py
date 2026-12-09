import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "SalePrice"


def metriques(y_vrai, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_vrai, y_pred))),
        "MAE": float(mean_absolute_error(y_vrai, y_pred)),
        "R2": float(r2_score(y_vrai, y_pred)),
    }


with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")

m_train = metriques(train[TARGET], model.predict(train.drop(columns=[TARGET])))
m_test = metriques(test[TARGET], model.predict(test.drop(columns=[TARGET])))

os.makedirs("reports", exist_ok=True)
with open("reports/metrics.json", "w") as f:
    json.dump({"train": m_train, "test": m_test}, f, indent=2)

print(f"RMSE train : {m_train['RMSE']:,.0f} $")
print(f"RMSE test  : {m_test['RMSE']:,.0f} $")
print(f"MAE  test  : {m_test['MAE']:,.0f} $")
print(f"R²   test  : {m_test['R2']:.3f}")
# test