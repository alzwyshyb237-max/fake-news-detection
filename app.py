#
# Fake News Detection Project (درجات اللون الأصفر)

# 1. Import Libraries
import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# إعداد تصميم الرسوم البيانية
sns.set_theme(style="whitegrid")

# 2. Load Dataset
data = pd.read_csv("fake_news_dataset.csv")

print("Dataset Shape:")
print(data.shape)

print("\nDataset Columns:")
print(data.columns.tolist())

print("\nLabel Distribution:")
print(data["label"].value_counts())

# --- رسم بياني 1: توزيع الفئات بدرجات اللون الأصفر ---
plt.figure(figsize=(7, 5))
# استخدمنا palette="YlOrBr" (Yellow-Orange-Brown) ليعطيك تدرجات ممتازة للأصفر
sns.countplot(x=data["label"], palette="YlOrBr")
plt.title("Distribution of the Fake News Labels", fontsize=12, fontweight='bold')
plt.xlabel("label type", fontsize=10)
plt.ylabel("count", fontsize=10)
plt.savefig("label_distribution_yellow.png", dpi=300, bbox_inches='tight')
plt.show()

# 3. Clean Dataset
data = data.drop_duplicates()
data = data.dropna(subset=["text", "label"])

print("\nDataset After Cleaning:")
print(data.shape)

# 4. Text Preprocessing
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

data["clean_text"] = data["text"].apply(clean_text)

print("\nCleaned Text:")
print(data[["clean_text", "label"]].head())

# 5. Define Features and Target
X = data["clean_text"]
y = data["label"]

# 6. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# 7. TF-IDF
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

print("\nTF-IDF Shape:")
print(X_train.shape)

model_accuracies = {}

# 8. Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
model_accuracies["Logistic Regression"] = lr_acc

# 9. Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)
model_accuracies["Naive Bayes"] = nb_acc

# 10. Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
model_accuracies["Random Forest"] = rf_acc

# --- رسم بياني 2: مقارنة النماذج بدرجات اللون الأصفر ---
plt.figure(figsize=(8, 5))
models = list(model_accuracies.keys())
accuracies = list(model_accuracies.values())

bars = sns.barplot(x=models, y=accuracies, palette="YlOrBr")
plt.title("Comparison of Model Accuracies", fontsize=12, fontweight='bold')
plt.xlabel("Algorithms", fontsize=10)
plt.ylabel("Accuracy Score", fontsize=10)
plt.ylim(0, 1.05)

for bar in bars.patches:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f"{height:.4f}", ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.savefig("model_comparison_yellow.png", dpi=300, bbox_inches='tight')
plt.show()

# 11. Save Best Model
joblib.dump(nb_model, "fake_news_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel Saved Successfully & Yellow-themed Visualizations Generated!")