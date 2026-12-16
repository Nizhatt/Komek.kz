# Trains the final model exactly like 18_Week4_FinalNotebook (SVR, rbf, C=1)
# and saves it as model.joblib for the app. Run once: python train_model.py
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from features import prepare, NUM_COLS

df = pd.read_csv("student-por.csv", sep=";")
df = df[df["G3"] > 0]                      # drop the 15 students with G3 = 0
y = df["G3"]
X = prepare(df.drop(columns=["G1", "G2", "G3"]))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scale = ColumnTransformer([("num", StandardScaler(), NUM_COLS)], remainder="passthrough")
model = Pipeline([("scale", scale), ("model", SVR(kernel="rbf", C=1))])
model.fit(X_train, y_train)               # scaler is fit on train only

pred = model.predict(X_test)
print("train/test:", X_train.shape, X_test.shape)
print("RMSE", round(np.sqrt(mean_squared_error(y_test, pred)), 3),
      "MAE", round(mean_absolute_error(y_test, pred), 3),
      "R2", round(r2_score(y_test, pred), 3))
joblib.dump({"model": model, "columns": list(X.columns)}, "model.joblib")
print("saved model.joblib")
