import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error
import joblib

df = pd.read_csv("D:\\BOOKS FOR TEACHING\\MLOPS_2026_Upgrade\\day1_mlops\\data\\data.csv")

# Preprocessing
#.....

# train-test-split"
X,y = df[["TV", "Radio", "Newspaper"]], df[["Sales"]]
xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=56)

model = LinearRegression()

model.fit(xtrain, ytrain)

ypred = model.predict(xtest)
r2 =  r2_score(ytest, ypred)
rmse  = root_mean_squared_error(ytest, ypred)

print(f"R2: {r2}")
print(f"RMSE: {rmse}")

# Dump model
joblib.dump(model, "models/linear_model.pkl")