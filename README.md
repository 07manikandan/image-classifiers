MobileNetV2 Image Classifier API

 Project Overview
 
This project is an image classification API built using MobileNetV2, Flask, and MySQL.
Users can upload images via a POST request It allows users to upload an image, predicts its category, and stores submission data in a database.

1. Classify the uploaded image using MobileNetV2.

2. Return the predicted category and confidence.

3. Store submission details (filename, category, confidence, timestamp) in a MySQL database for tracking.

 Configure MySQL

1. Create a database

 Tech Stack

1.Backend: Flask (Python)

2.Machine Learning Model: MobileNetV2 (TensorFlow / Keras)

3.Database: MySQL

4.Image Processing: Pillow, NumPy

5.Environment: Python 3.10
