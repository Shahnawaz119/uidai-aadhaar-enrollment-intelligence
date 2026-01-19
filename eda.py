import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/uidai_cleaned.csv")

state_enroll = (
    df.groupby("state")["total_enrollment"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

district_enroll = (
    df.groupby("district")["total_enrollment"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

age_dist = df[["age_0_5", "age_5_17", "age_18_greater"]].sum()

plt.figure(figsize=(12,6))
state_enroll.plot(kind="bar")
plt.xticks(rotation=45, ha="right")
plt.title("Top 10 States by Enrollment")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,6))
district_enroll.plot(kind="bar")
plt.xticks(rotation=45, ha="right")
plt.title("Top 10 Districts by Enrollment")
plt.tight_layout()
plt.show()

plt.figure()
age_dist.plot(kind="pie", autopct="%1.1f%%")
plt.title("Age Group Distribution")
plt.show()
