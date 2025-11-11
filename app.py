from flask import Flask, request, jsonify
import pickle
import re
import string

# Load model + vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

app = Flask(__name__)

def clean_text(t):
    t = t.lower()
    t = re.sub(r'\W', ' ', t)
    t = re.sub(r'https?://\S+|www\.\S+', '', t)
    t = re.sub(r'<.*?>+', '', t)
    t = re.sub(r'[%s]' % re.escape(string.punctuation), '', t)
    t = re.sub(r'\n', ' ', t)
    t = re.sub(r'\w*\d\w*', '', t)
    return t

@app.route("/")
def home():
    return "✅ Fake News Predictor is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    cleaned = clean_text(text)
    x = vectorizer.transform([cleaned])
    pred = model.predict(x)[0]
    result = "FAKE" if pred == 0 else "REAL"
    return jsonify({"prediction": result})

if __name__ == "__main__":
    print("✅ Server started at http://127.0.0.1:5000")
    app.run(debug=True)
