import os
import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression

TARGET = "SalePrice"

train = pd.read_csv("data/processed/train.csv")
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

model = LinearRegression()
model.fit(X_train, y_train)
print("Nombre de coefficients :", len(model.coef_))

os.makedirs("models", exist_ok=True)
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Modèle sauvegardé : models/model.pkl")