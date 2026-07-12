import pandas as pd
import re
from tkinter import *
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
try:
    data = pd.read_csv("news.csv")
except Exception as e:
    print("❌ Error loading file:", e)
    exit()
if not {"title", "text", "label"}.issubset(data.columns):
    print("❌ CSV must contain columns: title, text, label")
    exit()
data = data.dropna()
data_real = data[data["label"] == 1]
data_fake = data[data["label"] == 0]
min_len = min(len(data_real), len(data_fake))
data = pd.concat([
    data_real.sample(min_len, random_state=42),
    data_fake.sample(min_len, random_state=42)
])
data["content"] = data["title"].astype(str) + " " + data["text"].astype(str)
def clean(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text
data["content"] = data["content"].apply(clean)
X = data["content"]
y = data["label"]
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)
pred = model.predict(X_test_vec)
print("✅ Model Accuracy:", accuracy_score(y_test, pred))
def predict_news(text):
    text = clean(text)
    vec = vectorizer.transform([text])
    result = model.predict(vec)
    if result[0] == 1:
        return "Real News"
    else:
        return "Fake News"
def check_news():
    user_text = text_box.get("1.0", END).strip()
    if user_text == "":
        result_label.config(text="⚠️ Please enter news!", fg="orange")
    else:
        result = predict_news(user_text)
        if result == "Real News":
            result_label.config(text=result, fg="green")
        else:
            result_label.config(text=result, fg="red")
root = Tk()
root.title("Fake News Detection System")
root.geometry("500x400")
Label(root, text="Fake News Detection", font=("Arial", 16, "bold")).pack(pady=10)
text_box = Text(root, height=8, width=50)
text_box.pack(pady=10)
Button(root, text="Check News", command=check_news, bg="blue", fg="white").pack(pady=10)
result_label = Label(root, text="", font=("Arial", 12))
result_label.pack(pady=10)
root.mainloop()





