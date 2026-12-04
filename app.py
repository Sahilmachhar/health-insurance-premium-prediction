# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and encoders
# model = joblib.load("insurance_model.pkl")
# label_encoders = joblib.load("label_encoders.pkl")
# feature_names = joblib.load("feature_names.pkl")
model = joblib.load("models/insurance_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")
feature_names = joblib.load("models/feature_names.pkl")


@app.route("/")
def home():
    # Ensure template always has these variables
    return render_template(
        "index.html",
        feature_names=feature_names,
        prediction_text=None,
        input_data=None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        features = []
        input_data = {}

        for feature in feature_names:
            value = request.form.get(feature)
            input_data[feature] = value

            # Check if feature needs encoding
            if feature in label_encoders:
                try:
                    encoded_value = label_encoders[feature].transform([value])[0]
                    features.append(encoded_value)
                except Exception:
                    return render_template(
                        "index.html",
                        prediction_text=f"Error: Invalid value for {feature}",
                        feature_names=feature_names,
                        input_data=input_data,
                    )
            else:
                features.append(float(value))

        # Make prediction
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Insurance Premium: ₹{prediction:,.2f}",
            feature_names=feature_names,
            input_data=input_data,
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}",
            feature_names=feature_names,
            input_data=request.form if request.form else None,
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        features = []

        for feature in feature_names:
            value = data.get(feature)
            if value is None:
                return jsonify({"error": f"Missing feature: {feature}"}), 400

            if feature in label_encoders:
                encoded_value = label_encoders[feature].transform([value])[0]
                features.append(encoded_value)
            else:
                features.append(float(value))

        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)[0]

        return jsonify({"prediction": float(prediction), "status": "success"})

    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
