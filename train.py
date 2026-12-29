"""Create demo data, train Linear Regression, export the model for both apps.
To use real data: replace data/ev_data.csv (same columns) and run: python train.py --real"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
CSV = ROOT / "data" / "ev_data.csv"

def make_data(n=2000, seed=42):
    """Synthetic trips (assumed behaviour, NOT measurements from a real vehicle)."""
    r = np.random.default_rng(seed)
    b, s, t = r.uniform(5, 100, n), r.uniform(15, 100, n), r.uniform(5, 45, n)
    per_pct = 2.85 - 0.00025 * (s - 35) ** 2 - 0.012 * np.abs(t - 24)
    km = b * per_pct * r.normal(1, 0.04, n)
    return pd.DataFrame({"battery": b, "speed": s, "temperature": t, "range_km": km}).round(2)

def features(df):
    # The model learns km per 1% battery, so 0% battery always gives 0 km.
    return np.column_stack([df.speed, df.speed ** 2, (df.temperature - 24).abs()])

def train():
    if "--real" not in sys.argv:
        CSV.parent.mkdir(exist_ok=True)
        make_data().to_csv(CSV, index=False)
    df = pd.read_csv(CSV)
    df = df[df.battery > 0]
    tr, te = train_test_split(df, test_size=0.2, random_state=1)
    m = LinearRegression().fit(features(tr), tr.range_km / tr.battery)
    pred = m.predict(features(te)) * te.battery
    model = {"intercept": float(m.intercept_), "coef": [float(c) for c in m.coef_],
             "mae": round(float(mean_absolute_error(te.range_km, pred)), 1),
             "r2": round(float(r2_score(te.range_km, pred)), 3)}
    (ROOT / "docs" / "model.js").write_text("window.MODEL = " + json.dumps(model) + ";\n")
    return model

def predict(model, battery, speed, temperature):
    c = model["coef"]
    per_pct = model["intercept"] + c[0]*speed + c[1]*speed**2 + c[2]*abs(temperature - 24)
    return max(0.0, battery * per_pct)

if __name__ == "__main__":
    m = train()
    print("Test MAE (km):", m["mae"], " R2:", m["r2"])
    print("Example 80%, 40 km/h, 30 C ->", round(predict(m, 80, 40, 30)), "km")
