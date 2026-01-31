from flask import Flask, request, jsonify
import joblib
import numpy as np
from pymongo import MongoClient
from datetime import datetime
from bson.json_util import dumps
from flask_cors import CORS

# Flask app initialize
app = Flask(__name__)

CORS(app)
# Load trained model & scaler
model = joblib.load("model/intrusion_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["nids_db"]
logs_collection = db["prediction_logs"]

# Expected input features
EXPECTED_FEATURES = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes',
    'land','wrong_fragment','urgent','hot','num_failed_logins',
    'logged_in','num_compromised','root_shell','su_attempted','num_root',
    'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
    'is_host_login','is_guest_login','count','srv_count','serror_rate',
    'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
    'diff_srv_rate','srv_diff_host_rate','dst_host_count',
    'dst_host_srv_count','dst_host_same_srv_rate',
    'dst_host_diff_srv_rate','dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate',
    'dst_host_srv_rerror_rate'
]

# Home route
@app.route("/")
def home():
    return "NIDS Backend is Running"

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # 1️⃣ Empty JSON check
        if not data:
            return jsonify({"error": "Empty JSON body"}), 400

        # 2️⃣ Missing fields check
        missing = [f for f in EXPECTED_FEATURES if f not in data]
        if missing:
            return jsonify({
                "error": "Missing required fields",
                "fields": missing
            }), 400

        # 3️⃣ Convert to float
        features = []
        for feature in EXPECTED_FEATURES:
            try:
                features.append(float(data[feature]))
            except ValueError:
                return jsonify({
                    "error": f"Invalid data type for field: {feature}"
                }), 400

        # 4️⃣ ML inference
        features = np.array(features).reshape(1, -1)
        features = scaler.transform(features)

        prediction = model.predict(features)[0]
        confidence = model.predict_proba(features)[0][prediction]

        # 5️⃣ DATABASE LOGGING
        log_entry = {
            "timestamp": datetime.utcnow(),
            "prediction": "Normal" if prediction == 0 else "Attack",
            "confidence": round(float(confidence), 3),
            "features": dict(zip(EXPECTED_FEATURES, features.flatten().tolist()))
        }
        logs_collection.insert_one(log_entry)

        # 6️⃣ Response
        return jsonify({
            "prediction": "Normal" if prediction == 0 else "Attack",
            "confidence": round(float(confidence), 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    try:
        total = logs_collection.count_documents({})
        attacks = logs_collection.count_documents({"prediction": "Attack"})
        normal = logs_collection.count_documents({"prediction": "Normal"})

        return jsonify({
            "total_requests": total,
            "attack_count": attacks,
            "normal_count": normal
        })

    except Exception as e:

        return jsonify({"error": str(e)}), 500
@app.route("/logs", methods=["GET"])
def logs():
    try:
        records = logs_collection.find().sort("timestamp", -1).limit(10)
        return dumps(records)

    except Exception as e:
        return jsonify({"error": str(e)}), 500



# Run app
if __name__ == "__main__":
    app.run(debug=True)
    
