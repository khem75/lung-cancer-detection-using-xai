import os
import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, send_file
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from datetime import datetime
from reportlab.pdfgen import canvas
import gradcam

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "model.h5"

# Load model lazily on first prediction or startup
model = None
def get_model():
    global model
    if model is None:
        model = load_model(MODEL_PATH)
    return model

IMG_SIZE = 224


def preprocess(img_path):
    img = image.load_img(
        img_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_label(img_path):
    net = get_model()
    processed = preprocess(img_path)
    prediction = net.predict(processed)[0]
    
    # Class mapping from folders (alphabetical order): benign, malignant, normal
    classes = ["Benign", "Malignant", "Normal"]
    idx = np.argmax(prediction)
    label = classes[idx]
    confidence = prediction[idx] * 100
    
    probabilities = {
        "benign": round(float(prediction[0]) * 100, 2),
        "malignant": round(float(prediction[1]) * 100, 2),
        "normal": round(float(prediction[2]) * 100, 2)
    }
    return label, round(confidence, 2), probabilities, idx


def make_gradcam(img_path, class_idx):
    net = get_model()
    processed = preprocess(img_path)
    last_conv_layer_name = gradcam.get_last_conv_layer(net)
    heatmap = gradcam.generate_gradcam(net, processed, last_conv_layer_name, class_idx)
    
    heatmap_path = os.path.join(
        UPLOAD_FOLDER,
        "heatmap.jpg"
    )
    gradcam.overlay_heatmap(img_path, heatmap, heatmap_path)
    return heatmap_path


def generate_pdf(
    patient,
    label,
    confidence,
    img_path,
    heatmap_path,
    doctor_notes,
    p_normal,
    p_benign,
    p_malignant
):
    pdf_path = os.path.join(
        UPLOAD_FOLDER,
        "report.pdf"
    )
    
    # Setup canvas (A4 Dimensions: 595.27 x 841.89 points)
    c = canvas.Canvas(pdf_path, pagesize=(595.27, 841.89))
    
    # --- HEADER BAR ---
    c.setFillColorRGB(0.058, 0.09, 0.165) # Dark navy (#0f172a)
    c.rect(0, 770, 595.27, 72, fill=1, stroke=0)
    
    c.setFillColorRGB(1.0, 1.0, 1.0)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(30, 810, "PULMOSCAN AI - DIAGNOSTIC REPORT")
    
    c.setFillColorRGB(0.137, 0.827, 0.933) # Cyan accent
    c.setFont("Helvetica-Bold", 10)
    c.drawString(30, 792, "CLINICAL DECISION SUPPORT WORKSTATION  |  EXPLAINABLE AI (XAI)")
    
    # Date timestamp on top right
    c.setFillColorRGB(1.0, 1.0, 1.0)
    c.setFont("Helvetica", 9)
    date_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    c.drawRightString(565, 800, f"Generated: {date_str}")
    
    # --- PATIENT INFO BLOCK ---
    c.setFillColorRGB(0.95, 0.96, 0.98) # Light gray-blue
    c.rect(30, 660, 535.27, 95, fill=1, stroke=1)
    
    c.setFillColorRGB(0.0, 0.0, 0.0)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(45, 735, "PATIENT INFORMATION")
    c.setFont("Helvetica", 10)
    c.drawString(45, 715, f"Patient Name/ID:  {patient}")
    c.drawString(45, 695, f"Date of Analysis:  {datetime.now().strftime('%B %d, %Y')}")
    
    c.setFont("Helvetica-Bold", 11)
    c.drawString(300, 735, "DIAGNOSTIC OUTCOME")
    
    # Severity indicator color
    if label == "Malignant":
        c.setFillColorRGB(0.87, 0.15, 0.15) # Red
        result_text = "MALIGNANT CARCINOMA DETECTED"
    elif label == "Benign":
        c.setFillColorRGB(0.96, 0.62, 0.04) # Yellow/Amber
        result_text = "BENIGN LESION DETECTED"
    else:
        c.setFillColorRGB(0.06, 0.72, 0.39) # Green
        result_text = "NO DETECTABLE CANCER (NORMAL)"
        
    c.setFont("Helvetica-Bold", 11)
    c.drawString(300, 715, result_text)
    c.setFillColorRGB(0.3, 0.3, 0.3)
    c.setFont("Helvetica", 10)
    c.drawString(300, 695, f"Primary Classification Confidence: {confidence}%")
    
    # --- VISUAL DIAGNOSTICS (SIDE-BY-SIDE) ---
    c.setFillColorRGB(0.0, 0.0, 0.0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(30, 630, "PULMONARY IMAGING & LOCALIZATION")
    
    # Original Scan Frame
    c.setFillColorRGB(0.95, 0.96, 0.98)
    c.rect(30, 420, 250, 200, fill=1, stroke=1)
    c.drawImage(img_path, 35, 430, width=240, height=180)
    c.setFillColorRGB(0.2, 0.2, 0.2)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(35, 410, "Fig A: Original Chest CT Scan")
    
    # Heatmap Frame
    c.setFillColorRGB(0.95, 0.96, 0.98)
    c.rect(315, 420, 250, 200, fill=1, stroke=1)
    c.drawImage(heatmap_path, 320, 430, width=240, height=180)
    c.setFillColorRGB(0.2, 0.2, 0.2)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(320, 410, "Fig B: Grad-CAM Saliency Explanation")
    
    # --- CLASSIFICATION PROBABILITIES MATRIX ---
    c.setFillColorRGB(0.0, 0.0, 0.0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(30, 375, "QUANTITATIVE PROBABILITY MATRIX")
    
    # Background card
    c.setFillColorRGB(0.98, 0.98, 0.99)
    c.rect(30, 280, 535.27, 85, fill=1, stroke=1)
    
    # Horizontal bars
    y_pos = 345
    probs = [
        ("Normal / Healthy Lung Tissue", float(p_normal), (0.06, 0.72, 0.39)),
        ("Benign Nodule (Non-Cancerous)", float(p_benign), (0.96, 0.62, 0.04)),
        ("Malignant Carcinoma (Cancerous)", float(p_malignant), (0.87, 0.15, 0.15))
    ]
    
    for class_name, p_val, color in probs:
        c.setFillColorRGB(0.1, 0.1, 0.1)
        c.setFont("Helvetica", 9)
        c.drawString(45, y_pos, f"{class_name}: {p_val}%")
        
        # Draw background bar
        c.setFillColorRGB(0.88, 0.89, 0.91)
        c.rect(260, y_pos, 220, 8, fill=1, stroke=0)
        
        # Draw filled bar
        c.setFillColorRGB(*color)
        c.rect(260, y_pos, 2.2 * p_val, 8, fill=1, stroke=0)
        y_pos -= 24
        
    # --- PHYSICIAN ANNOTATIONS ---
    c.setFillColorRGB(0.0, 0.0, 0.0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(30, 250, "PHYSICIAN DIAGNOSTIC OBSERVATIONS")
    
    c.setFillColorRGB(0.98, 0.98, 0.99)
    c.rect(30, 130, 535.27, 105, fill=1, stroke=1)
    
    c.setFillColorRGB(0.1, 0.1, 0.1)
    c.setFont("Helvetica", 9.5)
    
    # Wrap text cleanly
    notes = doctor_notes if doctor_notes.strip() else "No additional diagnostic remarks recorded."
    text_object = c.beginText(40, 215)
    text_object.setLeading(14)
    
    # Simple line-wrap
    words = notes.split()
    current_line = []
    for word in words:
        current_line.append(word)
        if len(" ".join(current_line)) > 90:
            text_object.textLine(" ".join(current_line[:-1]))
            current_line = [word]
    if current_line:
        text_object.textLine(" ".join(current_line))
    c.drawText(text_object)
    
    # --- FOOTER SIGNATURE BLOCK ---
    c.line(30, 110, 565, 110)
    
    c.setFillColorRGB(0.3, 0.3, 0.3)
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(30, 95, "Disclaimer: This output is produced by an Explainable AI diagnostic prototype to support clinical assessment.")
    c.drawString(30, 83, "Final therapeutic decisions must be verified by pathological biopsy and clinical correlation.")
    
    # Sign-off line
    c.setFillColorRGB(0.1, 0.1, 0.1)
    c.line(380, 55, 540, 55)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString(460, 43, "Authorized Oncologist / Radiologist Signature")
    
    c.showPage()
    c.save()
    return pdf_path


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        patient = request.form.get("patient_name", "Anonymous Patient")
        file = request.files.get("file")
        doctor_notes = request.form.get("doctor_notes", "")
        
        fallback_path = os.path.join("dataset", "test", "malignant", "Malignant case (1).jpg")
        
        if file and file.filename != "":
            filepath = os.path.join(
                UPLOAD_FOLDER,
                file.filename
            )
            file.save(filepath)
        else:
            filepath = os.path.join(
                UPLOAD_FOLDER,
                "sample_ct_scan.jpg"
            )
            import shutil
            if os.path.exists(fallback_path):
                shutil.copy(fallback_path, filepath)
            else:
                # Fallback to any existing file in upload folder if fallback path fails
                filepath = fallback_path
        
        # Analyze using the 3-class prediction model
        label, confidence, probabilities, idx = predict_label(filepath)
        
        # Make explainable Grad-CAM visualization targeting the winning class
        heatmap_path = make_gradcam(filepath, idx)
        
        return render_template(
            "index.html",
            patient=patient,
            label=label,
            confidence=confidence,
            probabilities=probabilities,
            img_path=filepath,
            heatmap_path=heatmap_path,
            doctor_notes=doctor_notes
        )
    return render_template("index.html")


@app.route("/download", methods=["POST"])
def download():
    patient = request.form["patient"]
    label = request.form["label"]
    confidence = float(request.form["confidence"])
    img_path = request.form["img_path"]
    heatmap_path = request.form["heatmap_path"]
    doctor_notes = request.form.get("doctor_notes", "")
    
    # Class probabilities passed through form
    p_normal = request.form.get("p_normal", 0.0)
    p_benign = request.form.get("p_benign", 0.0)
    p_malignant = request.form.get("p_malignant", 0.0)
    
    pdf = generate_pdf(
        patient,
        label,
        confidence,
        img_path,
        heatmap_path,
        doctor_notes,
        p_normal,
        p_benign,
        p_malignant
    )
    
    return send_file(
        pdf,
        as_attachment=True,
        download_name=f"PulmoScanAI_{patient.replace(' ', '_')}_Report.pdf"
    )


if __name__ == "__main__":
    app.run(debug=True)