from flask import Flask, render_template, request, send_file
import tensorflow as tf
import numpy as np
from PIL import Image
import pickle
import os

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("pneumonia_model.h5")

# Load class names
with open("class_names.pkl", "rb") as f:
    class_names = pickle.load(f)

# Preprocess
def preprocess_image(image):
    img = image.convert('L')
    img = img.resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 150, 150, 1)
    return img_array

# Home
@app.route('/')
def home():
    return render_template("index.html")

# Predict
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    patient_name = request.form.get('patient_name', 'Unknown')

    # Save image
    os.makedirs("static", exist_ok=True)
    image_path = "static/uploaded.jpg"
    file.save(image_path)

    image = Image.open(image_path)

    processed = preprocess_image(image)

    prediction = model.predict(processed)[0][0]

    if prediction > 0.5:
        result = "PNEUMONIA"
        confidence = prediction
    else:
        result = "NORMAL"
        confidence = 1 - prediction

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence * 100, 2),
        patient_name=patient_name,
        image_path=image_path
    )

# Download PDF
@app.route('/download', methods=['POST'])
def download():
    prediction = request.form['prediction']
    confidence = request.form['confidence']
    patient_name = request.form.get('patient_name', 'Unknown')
    image_path = request.form.get('image_path', '')

    file_path = "report.pdf"

    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []

    # Header
    content.append(Paragraph("City Hospital Diagnostic Center", styles['Title']))

    # Date
    date = datetime.now().strftime("%d-%m-%Y")
    content.append(Paragraph(f"Date: {date}", styles['Normal']))

    # Patient
    content.append(Paragraph(f"Patient Name: {patient_name}", styles['Normal']))

    content.append(Spacer(1, 10))

    # Image
    if os.path.exists(image_path):
        content.append(RLImage(image_path, width=250, height=200))

    content.append(Spacer(1, 10))

    # Result
    content.append(Paragraph(f"Result: {prediction}", styles['Normal']))
    content.append(Paragraph(f"Confidence: {confidence}%", styles['Normal']))

    content.append(Spacer(1, 15))

    # Remarks
    if prediction == "PNEUMONIA":
        content.append(Paragraph("Doctor Remarks:", styles['Heading2']))
        content.append(Paragraph("Signs of pneumonia detected. Consult doctor immediately.", styles['Normal']))
    else:
        content.append(Paragraph("Doctor Remarks:", styles['Heading2']))
        content.append(Paragraph("No pneumonia detected. Maintain healthy lifestyle.", styles['Normal']))

    content.append(Spacer(1, 30))

    # Signature
    content.append(Paragraph("_____________________", styles['Normal']))
    content.append(Paragraph("Dr. AI Radiologist", styles['Normal']))

    doc.build(content)

    return send_file(file_path, as_attachment=True)

# Run
if __name__ == "__main__":
    app.run(debug=True)