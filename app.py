from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("breast_cancer_model.pkl")
scaler = joblib.load("breast_cancer_scaler.pkl")   

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = [float(x) for x in request.form.values()]
    features = np.array(features).reshape(1, -1)

    print("Feature count:", features.shape[1])

    
    features = scaler.transform(features)

    prediction = model.predict(features)

    result = "Malignant (Cancer)" if prediction[0] == 1 else "Benign (No Cancer)"

    return render_template("index.html", prediction_text=result)
if __name__ == "__main__":
    app.run()