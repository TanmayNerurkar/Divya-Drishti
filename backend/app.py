from flask import Flask, request, jsonify , render_template, request, redirect, url_for, send_from_directory
from flask_cors import CORS
import pandas as pd
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
import joblib
from twilio.rest import Client  # Only if using Twilio for SMS
import subprocess
import os
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)
CORS(app)

# ----------------- MongoDB Connection -----------------
client = MongoClient("mongodb://localhost:27017/")
db = client["drishti"]
temples = db["temples"]
bookings = db["bookings"]
users_col = db["users"]

# ----------------- Limits -----------------
DAILY_LIMIT = 100
SLOT_LIMIT = 34
SLOTS = ["Morning", "Afternoon", "Evening"]

# Parking slot ranges by vehicle type
PARKING_RANGES = {
    "Two-wheeler": range(1, 51),
    "Four-wheeler": range(51, 91),
    "Bus": range(91, 101)
}

user_details = {}

@app.route("/video")
def serve_video():
    return send_from_directory(r"D:\Desktop\drishti\my_flask_app\output", "output_video.mp4")


if __name__ == "__main__":
    app.run(debug=True, port=5000)


# # Paths
# UPLOAD_FOLDER = "input"
# OUTPUT_FOLDER = "output"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
# app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

# @app.route("/upload", methods=["POST"])
# def upload():
#     if "video" not in request.files:
#         return jsonify({"error": "No file part"}), 400
#     file = request.files["video"]
#     if file.filename == "":
#         return jsonify({"error": "No selected file"}), 400

#     # Save uploaded file
#     input_path = os.path.join(app.config["UPLOAD_FOLDER"], "input_video.mp4")
#     file.save(input_path)

#     output_path = os.path.join(app.config["OUTPUT_FOLDER"], "output_video.mp4")
#     file.save(output_path)

#     # Run peoplecount.py as subprocess
#     # Pass input/output paths as arguments
#     subprocess.run(["python", "D:\\Desktop\\drishti\\peoplecount.py", input_path, output_path])

#     return jsonify({"success": True, "output_video": "output_video.mp4"})

# @app.route("/video/<filename>")
# def get_video(filename):
#     return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


# ---------------- Twilio Config ----------------
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_NUMBER = os.getenv("TWILIO_NUMBER")
TEMPLE_AUTHORITY_NUMBER = os.getenv("TEMPLE_AUTHORITY_NUMBER")

twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)

@app.route("/trigger_emergency", methods=["POST"])
def trigger_emergency():
    data = request.get_json()
    name = data.get("name")
    number = data.get("number")
    latitude = data.get("latitude")
    longitude = data.get("longitude")

    if not all([name, number, latitude, longitude]):
        return jsonify({"status": "error", "message": "Missing fields!"})

    maps_link = f"https://www.google.com/maps?q={latitude},{longitude}"

    message_body = (
        f"🚨 EMERGENCY ALERT! 🚨\n"
        f"Name: {name}\n"
        f"Emergency Number: {number}\n"
        f"Location: {maps_link}"
    )

    try:
        message = twilio_client.messages.create(
    body=message_body,
    from_=TWILIO_NUMBER,
    to=TEMPLE_AUTHORITY_NUMBER
)

        return jsonify({"status": "success", "message": "Alert sent successfully!"})
    except Exception as e:
        print("Twilio error:", e)
        return jsonify({"status": "error", "message": str(e)})

# ----------------- Load Pre-trained Model -----------------
clf = joblib.load("crowd_model.pkl")                 # Pre-trained RandomForest
X_columns = joblib.load("crowd_model_columns.pkl")  # Columns used in training
try:
    explainer = joblib.load("crowd_model_explainer.pkl")  # SHAP explainer
except:
    explainer = None  # Optional: SHAP not available

# ----------------- Prediction Function -----------------
def predict_crowd(date_str, use_shap=True):
    try:
        date = pd.to_datetime(date_str)
    except:
        return {"error": "Invalid date format. Use YYYY-MM-DD"}

    # Build features
    basic_features = pd.DataFrame([{
        "day_of_week": date.dayofweek,
        "month": date.month,
        "day": date.day,
        "week_of_year": date.isocalendar().week
    }])

    # Add missing columns at once
    missing_cols = [col for col in X_columns if col not in basic_features.columns]
    if missing_cols:
        zeros = pd.DataFrame(0, index=basic_features.index, columns=missing_cols)
        df_new = pd.concat([basic_features, zeros], axis=1)
    else:
        df_new = basic_features
    df_new = df_new[X_columns]  # Ensure same column order

    # Predict
    pred = clf.predict(df_new)[0]
    prob = float(clf.predict_proba(df_new)[0][1])

    # Optional SHAP
    top_features = []
    if use_shap and explainer:
        try:
            shap_values = explainer.shap_values(df_new)
            # Safe indexing
            if isinstance(shap_values, list) and len(shap_values) == 2:
                contribs = list(zip(X_columns, shap_values[1][0]))
            else:
                contribs = list(zip(X_columns, shap_values[0][0]))
            top_features = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:5]
            top_features = [{"feature": f, "shap_value": float(v)} for f, v in top_features]
        except Exception as e:
            print("SHAP error:", e)
            top_features = []

    return {
        "date": date_str,
        "prediction": "CROWDED" if pred == 1 else "NOT CROWDED",
        "probability": prob,
        "top_features": top_features
    }

# ----------------- Flask Endpoints -----------------

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    date_str = data.get("date")
    if not date_str:
        return jsonify({"success": False, "message": "Date is required"}), 400

    result = predict_crowd(date_str, use_shap=False)  # SHAP disabled for fast response
    if "error" in result:
        return jsonify({"success": False, "message": result["error"]}), 400
    return jsonify({"success": True, "data": result})


@app.route("/book", methods=["POST"])
def book():
    try:
        data = request.json
        name = data.get("name")
        temple_id = data.get("temple_id")
        btype = data.get("type")
        vehicle = data.get("vehicle")
        vehicle_type = data.get("vehicle_type")
        date = data.get("date")
        slot = data.get("slot")

        if not all([name, temple_id, btype, date, slot]):
            return jsonify({"success": False, "message": "Missing required fields"}), 400

        try:
            temple_obj_id = ObjectId(temple_id)
        except:
            return jsonify({"success": False, "message": "Invalid temple ID"}), 400

        total_booked = bookings.count_documents({"temple_id": temple_obj_id, "date": date})
        if total_booked >= DAILY_LIMIT:
            return jsonify({"success": False, "message": "Daily booking limit reached"}), 400

        if btype == "Darshan":
            slot_booked = bookings.count_documents({
                "temple_id": temple_obj_id,
                "date": date,
                "slot": slot,
                "type": "Darshan"
            })
            if slot_booked >= SLOT_LIMIT:
                return jsonify({"success": False, "message": f"{slot} slot is full"}), 400

        parking_slot = None
        remaining = None
        if btype == "Parking":
            if not vehicle_type or vehicle_type not in PARKING_RANGES:
                return jsonify({"success": False, "message": "Invalid or missing vehicle type"}), 400

            booked_slots = [
                b.get("parking_slot") for b in bookings.find({
                    "temple_id": temple_obj_id,
                    "date": date,
                    "type": "Parking",
                    "vehicle_type": vehicle_type
                })
            ]

            for i in PARKING_RANGES[vehicle_type]:
                candidate = f"P{i}"
                if candidate not in booked_slots:
                    parking_slot = candidate
                    break

            if not parking_slot:
                return jsonify({"success": False, "message": f"All {vehicle_type} parking slots full"}), 400

            total = len(PARKING_RANGES[vehicle_type])
            remaining = total - (len(booked_slots) + 1)

        booking = {
            "name": name,
            "temple_id": temple_obj_id,
            "type": btype,
            "vehicle": vehicle,
            "vehicle_type": vehicle_type,
            "parking_slot": parking_slot,
            "date": date,
            "slot": slot,
            "created_at": datetime.utcnow()
        }
        result = bookings.insert_one(booking)

        return jsonify({
            "success": True,
            "booking_id": str(result.inserted_id),
            "message": "Booking confirmed!",
            "parking_slot": parking_slot,
            "vehicle_type": vehicle_type,
            "remaining_slots": remaining
        })

    except Exception as e:
        print("Error in /book:", e)
        return jsonify({"success": False, "message": str(e)}), 500


@app.route("/bookings", methods=["GET"])
def get_bookings():
    try:
        results = bookings.find().sort("created_at", -1)
        output = []
        for r in results:
            output.append({
                "booking_id": str(r.get("_id")),
                "name": r.get("name", ""),
                "temple_id": str(r.get("temple_id", "")),
                "type": r.get("type", ""),
                "vehicle": r.get("vehicle", ""),
                "vehicle_type": r.get("vehicle_type", ""),
                "parking_slot": r.get("parking_slot", ""),
                "date": r.get("date", ""),
                "slot": r.get("slot", ""),
                "created_at": r.get("created_at").strftime("%Y-%m-%d %H:%M:%S") if r.get("created_at") else ""
            })
        return jsonify(output)
    except Exception as e:
        print("Error in /bookings:", e)
        return jsonify({"success": False, "message": str(e)}), 500


@app.route("/temples", methods=["GET"])
def get_temples():
    try:
        results = temples.find()
        output = []
        for t in results:
            output.append({
                "_id": str(t.get("_id")),
                "name": t.get("name", ""),
                "location": t.get("location", "")
            })
        return jsonify(output)
    except Exception as e:
        print("Error in /temples:", e)
        return jsonify({"success": False, "message": str(e)}), 500


@app.route("/slots/<temple_id>/<date>", methods=["GET"])
def get_remaining_slots(temple_id, date):
    try:
        temple_obj_id = ObjectId(temple_id)
    except:
        return jsonify({"success": False, "message": "Invalid temple ID"}), 400

    remaining = {}
    for vtype, rng in PARKING_RANGES.items():
        booked = bookings.count_documents({
            "temple_id": temple_obj_id,
            "date": date,
            "type": "Parking",
            "vehicle_type": vtype
        })
        total = len(rng)
        remaining[vtype] = total - booked

    return jsonify(remaining)


# ----------------- RUN APP -----------------
if __name__ == "__main__":
    app.run(debug=True)
