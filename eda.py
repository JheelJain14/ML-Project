import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("IN_youtube_trending_data.csv")

# -----------------------------
# NULL CHECK
# -----------------------------
print("\n===== NULL VALUES =====")
print(df.isnull().sum())

# -----------------------------
# DATE CONVERSION
# -----------------------------
df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors='coerce')
df["trending_date"] = pd.to_datetime(df["trending_date"], errors='coerce')

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df["publish_hour"] = df["publishedAt"].dt.hour
df["title_length"] = df["title"].astype(str).apply(len)
df["tag_count"] = df["tags"].astype(str).apply(lambda x: len(x.split("|")))

df["engagement_rate"] = (df["likes"] + df["comment_count"]) / df["view_count"]
df["engagement_rate"].replace([np.inf, -np.inf], 0, inplace=True)
df["engagement_rate"].fillna(0, inplace=True)

# -----------------------------
# TARGET VARIABLE
# -----------------------------
df["target"] = (df["view_count"] > df["view_count"].median()).astype(int)

# -----------------------------
# LOG TRANSFORMATION (OUTLIER FIX)
# -----------------------------
df["view_count_log"] = np.log1p(df["view_count"])
df["likes_log"] = np.log1p(df["likes"])
df["comment_count_log"] = np.log1p(df["comment_count"])

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
df[["view_count_log","likes_log","comment_count_log"]] = scaler.fit_transform(
    df[["view_count_log","likes_log","comment_count_log"]]
)

# -----------------------------
# 📊 STATISTICAL SUMMARY (LIKE YOUR IMAGE)
# -----------------------------
selected_features = [
    "view_count_log",
    "likes_log",
    "comment_count_log",
    "engagement_rate",
    "publish_hour",
    "title_length",
    "tag_count"
]

print("\n===== STATISTICAL SUMMARY =====")
print(df[selected_features].describe())

# -----------------------------
# CLASS BALANCE
# -----------------------------
print("\n===== CLASS DISTRIBUTION =====")
print(df["target"].value_counts())

# -----------------------------
# CORRELATION
# -----------------------------
plt.figure()
corr = df[selected_features + ["target"]].corr()
sns.heatmap(corr, annot=True)
plt.title("Correlation Matrix")
plt.show()

# -----------------------------
# TARGET VS FEATURES
# -----------------------------
for col in ["view_count_log","likes_log","comment_count_log","engagement_rate"]:
    plt.figure()
    sns.boxplot(x="target", y=col, data=df)
    plt.title(f"{col} vs Target")
    plt.show()

# -----------------------------
# CATEGORY ANALYSIS
# -----------------------------
plt.figure()
df["categoryId"].value_counts().plot(kind='bar')
plt.title("Category Distribution")
plt.show()

# -----------------------------
# TIME ANALYSIS
# -----------------------------
plt.figure()
df["publish_hour"].value_counts().sort_index().plot(kind='bar')
plt.title("Upload Time Distribution")
plt.show()

# -----------------------------
# DISTRIBUTION (TARGET BASED)
# -----------------------------
plt.figure()
sns.histplot(data=df, x="view_count_log", hue="target", bins=50)
plt.title("View Distribution by Target")
plt.show()

# -----------------------------
# SCATTER RELATION
# -----------------------------
plt.figure()
sns.scatterplot(x="likes_log", y="comment_count_log", hue="target", data=df)
plt.title("Likes vs Comments")
plt.show()