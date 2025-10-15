from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from joblib import dump

# generate small dummy dataset
N = 500
rng = np.random.default_rng(42)
x1 = rng.normal(0, 5, size=N)
x2 = rng.normal(0, 5, size=N)
y  = 2*x1 + 1*x2 + rng.normal(0, 1, size=N)

df = pd.DataFrame({"x": x1, "y": x2, "target": y})
Path("data").mkdir(exist_ok=True)
df.to_csv("data/toy.csv", index=False)

# train model
X, Y = df[["x","y"]].values, df["target"].values
model = LinearRegression().fit(X, Y)

# save model
Path("models").mkdir(exist_ok=True)
dump(model, "models/model.joblib")
print("✅ Saved model to models/model.joblib")
