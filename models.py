import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("IN_youtube_trending_data.csv")

# -----------------------------
# PREPROCESSING
# -----------------------------
df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors='coerce')

df["publish_hour"] = df["publishedAt"].dt.hour
df["title_length"] = df["title"].astype(str).apply(len)
df["tag_count"] = df["tags"].astype(str).apply(lambda x: len(x.split("|")))

# Engagement rate (safe fix)
df["engagement_rate"] = (df["likes"] + df["comment_count"]) / df["view_count"]
df["engagement_rate"] = df["engagement_rate"].replace([np.inf, -np.inf], 0)
df["engagement_rate"] = df["engagement_rate"].fillna(0)

# Log transform
df["likes_log"] = np.log1p(df["likes"])
df["comment_count_log"] = np.log1p(df["comment_count"])

# -----------------------------
# TARGET (MULTI-CLASS)
# -----------------------------
q1 = df["view_count"].quantile(0.33)
q2 = df["view_count"].quantile(0.66)

def classify(x):
    if x <= q1:
        return "Low"
    elif x <= q2:
        return "Medium"
    else:
        return "High"

df["target"] = df["view_count"].apply(classify)

# -----------------------------
# FEATURES (NO DATA LEAKAGE)
# -----------------------------
features = [
    "likes_log",
    "comment_count_log",
    "engagement_rate",
    "publish_hour",
    "title_length",
    "tag_count"
]

X = df[features]
y = df["target"]

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# FUNCTION FOR MODEL + CM
# -----------------------------
def run_model(name, model):
    print("\n" + "="*50)
    print(name)
    print("="*50)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}\n")

    # Report
    print("Classification Report:\n")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=["Low","Medium","High"])

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Low","Medium","High"],
                yticklabels=["Low","Medium","High"])
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# -----------------------------
# RUN MODELS
# -----------------------------
run_model("Logistic Regression", LogisticRegression(max_iter=3000))

run_model("Support Vector Machine (SVM)", LinearSVC(max_iter=5000))

run_model("Decision Tree", DecisionTreeClassifier())

run_model("K-Nearest Neighbors (KNN)", KNeighborsClassifier())