import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import statsmodels.api as sm


# --------------------------------------------------
# 1. Load Data
# --------------------------------------------------

DATA_PATH = r"G:\marketing-roi-linear-regression\data\advertising.csv"

df = pd.read_csv(DATA_PATH)

print("\n=== Dataset Overview ===")
print(df.head())
print("\nShape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())


# --------------------------------------------------
# 2. Feature Selection
# --------------------------------------------------

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)


# --------------------------------------------------
# 3. Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain Size:", X_train.shape)
print("Test Size:", X_test.shape)


# --------------------------------------------------
# 4. Train Linear Regression Model
# --------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

print("\n=== Model Coefficients ===")
print("Intercept:", model.intercept_)
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")


# --------------------------------------------------
# 5. Model Evaluation
# --------------------------------------------------

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n=== Model Evaluation ===")
print("R2 Score:", r2)
print("MAE:", mae)
print("RMSE:", rmse)


# --------------------------------------------------
# 6. Residual Analysis
# --------------------------------------------------

residuals = y_test - y_pred

plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residuals)
plt.axhline(0, color="red")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot")

os.makedirs("../outputs", exist_ok=True)
plt.savefig("../outputs/residual_plot.png")
plt.close()

print("\nResidual plot saved to outputs folder.")


# --------------------------------------------------
# 7. Statistical Significance (Statsmodels)
# --------------------------------------------------

X_train_sm = sm.add_constant(X_train)
model_sm = sm.OLS(y_train, X_train_sm).fit()

print("\n=== Statistical Summary ===")
print(model_sm.summary())


# --------------------------------------------------
# 8. Example Prediction
# --------------------------------------------------

def predict_sales(tv, radio, newspaper):
    input_df = pd.DataFrame([[tv, radio, newspaper]],
                            columns=["TV", "Radio", "Newspaper"])
    return model.predict(input_df)[0]


example_prediction = predict_sales(200, 30, 20)

print("\nExample Prediction (TV=200, Radio=30, Newspaper=20):")
print("Predicted Sales:", example_prediction)
