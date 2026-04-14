from flask import Flask, request, jsonify
import cv2
import numpy as np
import pickle

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (64,64))
    img = img.flatten().reshape(1, -1)

    pred = model.predict(img)

    result = "Fresh" if pred[0] == 0 else "Stale"

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run()