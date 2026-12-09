import re
import joblib
from flask import Flask, render_template, request

app = Flask(__name__, template_folder=".", static_folder=".", static_url_path="")

# Tải bộ trích xuất đặc trưng và 4 mô hình đã huấn luyện
tfidf = joblib.load("tfidf_vectorizer.pkl")
models = joblib.load("sentiment_models.pkl")


def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def predict_single(model, vec):
    pred = int(model.predict(vec)[0])
    sentiment = "Positive" if pred == 1 else "Negative"

    # Lấy xác suất độ tin cậy (SVM đã bọc CalibratedClassifierCV nên sẽ ra %)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        confidence = round(float(max(proba)) * 100, 2)
    else:
        confidence = None

    return sentiment, confidence


@app.route("/", methods=["GET", "POST"])
def index():
    model_names = list(models.keys())
    selected_model = model_names[0]
    comment = ""
    error = None
    result = None
    results = None

    if request.method == "POST":
        selected_model = request.form.get("model", model_names[0])
        comment = request.form.get("comment", "").strip()
        action = request.form.get("action", "predict")

        cleaned = clean_text(comment)
        vec = tfidf.transform([cleaned])

        # Chặn trường hợp nhập tiếng Việt hoặc ký tự vô nghĩa (vector toàn số 0)
        if not cleaned or vec.nnz == 0:
            error = (
                "Vui lòng nhập đánh giá bằng tiếng Anh có nghĩa "
                "(mô hình chỉ hỗ trợ tiếng Anh, chưa hỗ trợ tiếng Việt)."
            )
        else:
            if action == "predict":
                model = models[selected_model]
                sentiment, confidence = predict_single(model, vec)
                result = {
                    "model": selected_model,
                    "sentiment": sentiment,
                    "confidence": confidence,
                }
            elif action == "compare":
                results = []
                for name, model in models.items():
                    sentiment, confidence = predict_single(model, vec)
                    results.append(
                        {
                            "model": name,
                            "sentiment": sentiment,
                            "confidence": confidence,
                        }
                    )

    return render_template(
        "index.html",
        models=model_names,
        selected_model=selected_model,
        comment=comment,
        error=error,
        result=result,
        results=results,
    )


if __name__ == "__main__":
    app.run(debug=True)