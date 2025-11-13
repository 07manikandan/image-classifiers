# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
# IMAGE CLASSIFIER USING MOBILENETV2 + FLASK + MYSQL
# 1. Upload image via POST
# 2. Predict category + confidence
# 3. Store submission data in MySQL
# //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

from flask import Flask, request, jsonify
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import mysql.connector
from datetime import datetime

# /////////////////////////////////////////// 1. Flask setup ///////////////////////////////////////////////////////////

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

#///////////////////////////////////////////// 2. MySQL setup //////////////////////////////////////////////////////////

db_config = {
    "host": "localhost",
    "user": "root",
    "password": "manimanosu",
    "database": "image_classifier_db"
}

def init_db():
    conn = mysql.connector.connect(**db_config)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS submissions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            filename VARCHAR(255),
            category VARCHAR(255),
            confidence FLOAT,
            timestamp DATETIME
        )
    """)
    conn.commit()
    conn.close()
    print("MySQL database initialized.")

def log_submission(filename, category, confidence):
    conn = mysql.connector.connect(**db_config)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO submissions (filename, category, confidence, timestamp)
        VALUES (%s, %s, %s, %s)
    """, (filename, category, confidence, datetime.now()))
    conn.commit()
    conn.close()
    print(f"Logged: {filename}, Category: {category}, Confidence: {confidence}%")

init_db()

#////////////////////////////////////////// 3. Model and preprocessing /////////////////////////////////////////////////

model = tf.keras.applications.MobileNetV2(weights="imagenet")
decode_predictions = tf.keras.applications.mobilenet_v2.decode_predictions

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return img_array

def predict_image(image_path):
    img_array = load_image(image_path)
    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=1)[0][0]
    category = decoded[1]
    confidence = float(decoded[2]) * 100
    return category, confidence

#/////////////////////////////////////////////// 4. Flask Routes ///////////////////////////////////////////////////////

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Welcome to MobileNetV2 Image Classifier API"})

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]

    # Save image
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # Predict
    category, confidence = predict_image(file_path)

    # Log submission in MySQL
    log_submission(file.filename, category, confidence)

    return jsonify({"label": category, "confidence": f"{confidence:.2f}%"})

if __name__ == "__main__":
    app.run(debug=True)
