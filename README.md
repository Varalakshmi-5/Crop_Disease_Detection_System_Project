# 🌾 Advanced Crop Disease Predictor

A deep learning-based system for identifying plant diseases from images. This application uses TensorFlow/Keras with a EfficientNetB0 architecture for accurate disease classification.

## Features

- **Deep Learning Model**: Transfer learning with EfficientNetB0
- **Web Interface**: Flask-based web application for easy use
- **Batch Processing**: Predict multiple images at once
- **Detailed Results**: Shows top predictions with confidence scores
- **Responsive Design**: Works on desktop and mobile devices

## Installation

1. Clone this repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the application:
   ```
   python crop_disease.py
   ```
   (or `python simple_app.py` for a quick test without TensorFlow)
4. Open http://localhost:5000 in your browser

## Login / Authentication

The app now requires users to sign in before uploading images or viewing predictions.

- Visit **/register** to create an account (username, email, password).
- Visit **/login** to sign in.
- Visit **/logout** to end your session.

User accounts are stored in a local SQLite database (`users.db`), created automatically the
first time the app runs. Passwords are never stored in plain text -- they are hashed with
Werkzeug's `generate_password_hash` (PBKDF2/scrypt) before being saved.
