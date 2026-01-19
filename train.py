import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
import pickle
import os

df1 = pd.read_csv("data/file1.csv")
df2 = pd.read_csv("data/file2.csv")
df3 = pd.read_csv("data/file3.csv")

df = pd.concat([df1, df2, df3], ignore_index=True)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna()

df["total_enrollment"] = (
    df["age_0_5"] + df["age_5_17"] + df["age_18_greater"]
)

df = df[df["total_enrollment"] > 0]

df.to_csv("data/uidai_cleaned.csv", index=False)

le_state = LabelEncoder()
le_district = LabelEncoder()

df["state_enc"] = le_state.fit_transform(df["state"].astype(str))
df["district_enc"] = le_district.fit_transform(df["district"].astype(str))

X = df[["state_enc", "district_enc", "pincode", "total_enrollment"]]

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X)

df["anomaly"] = model.predict(X)

os.makedirs("model", exist_ok=True)

with open("model/anomaly_model.pkl", "wb") as f:
    pickle.dump(model, f)

df.to_csv("data/uidai_final.csv", index=False)

print("Training completed successfully")
print(df["anomaly"].value_counts())
