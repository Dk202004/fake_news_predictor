import pandas as pd
import re, string, pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# MODELS
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

# METRICS
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ------------------------
# TEXT CLEANING
# ------------------------
def clean_text(t):
    t = t.lower()
    t = re.sub(r'\W', ' ', t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    t = re.sub(r'<.*?>+', '', t)
    t = re.sub(r'[%s]' % re.escape(string.punctuation), '', t)
    t = re.sub(r'\n', ' ', t)
    t = re.sub(r'\w*\d\w*', '', t)
    return t


# ------------------------
# LOAD DATA
# ------------------------
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true], axis=0).reset_index(drop=True)
df = df[["text", "label"]].dropna()

df["text"] = df["text"].astype(str).apply(clean_text)

X = df["text"]
y = df["label"]

# ------------------------
# TRAIN TEST SPLIT
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ------------------------
# TF-IDF VECTORIZER
# ------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# ------------------------
# MODEL LIST
# ------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
}

# ------------------------
# TRAIN + EVALUATE
# ------------------------
results = {}
best_acc = 0
best_model = None
best_name = ""

print("\n🔵 Training Models...")

for name, model in models.items():
    print(f"\n➡ Training {name}...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    print(f"{name} → Accuracy: {acc:.4f}")
    print(f" Precision: {prec:.4f}")
    print(f" Recall:    {rec:.4f}")
    print(f" F1-score:  {f1:.4f}")
    print(" Confusion Matrix:")
    print(confusion_matrix(y_test, pred))

    results[name] = acc

    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

# ------------------------
# ENSEMBLE MODEL
# ------------------------
print("\n⭐ Training Ensemble Model...")

estimators = [
    ('lr', LogisticRegression(max_iter=2000)),
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier()),
    ('gb', GradientBoostingClassifier())
]

ensemble = VotingClassifier(estimators=estimators, voting='hard')
ensemble.fit(X_train, y_train)

pred_ens = ensemble.predict(X_test)

acc_ens = accuracy_score(y_test, pred_ens)
prec_ens = precision_score(y_test, pred_ens)
rec_ens = recall_score(y_test, pred_ens)
f1_ens = f1_score(y_test, pred_ens)

print("\n✅ Ensemble Results")
print(f"Accuracy: {acc_ens:.4f}")
print(f"Precision: {prec_ens:.4f}")
print(f"Recall:    {rec_ens:.4f}")
print(f"F1-score:  {f1_ens:.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred_ens))


results["Ensemble"] = acc_ens

if acc_ens > best_acc:
    best_acc = acc_ens
    best_model = ensemble
    best_name = "Ensemble"


# ------------------------
# SHOW SUMMARY
# ------------------------
print("\n✅ MODEL ACCURACY SUMMARY")
for name, acc in results.items():
    print(f"{name}: {acc:.4f}")

print(f"\n🏆 BEST MODEL = {best_name} ({best_acc:.4f})")

# ------------------------
# SAVE BEST MODEL
# ------------------------
pickle.dump(best_model, open("fake_news_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\n✅ Saved: fake_news_model.pkl")
print("✅ Saved: vectorizer.pkl")
