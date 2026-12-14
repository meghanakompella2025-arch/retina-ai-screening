
import uuid
import logging
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file
)

from werkzeug.utils import secure_filename

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "retina_ai_final.keras"

UPLOAD_DIR = PROJECT_DIR / "uploads"
GRADCAM_DIR = PROJECT_DIR / "outputs" / "gradcam"
REPORT_DIR = PROJECT_DIR / "reports"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
MAX_FILE_SIZE = 15 * 1024 * 1024

GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

logging.basicConfig(level=logging.INFO)


# ==================================================
# 2. LOAD TRAINED MODEL
# ==================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("RETINA AI model loaded successfully!")


# ==================================================
# 3. BUILD GRAD-CAM MODEL
# ==================================================

augmentation_layer = model.layers[1]
base_model = model.layers[2]
pooling_layer = model.layers[3]
dropout_layer = model.layers[4]
classifier_layer = model.layers[5]

inputs = model.input

augmented = augmentation_layer(
    inputs,
    training=False
)

conv_outputs = base_model(
    augmented,
    training=False
)

x = pooling_layer(conv_outputs)
x = dropout_layer(x, training=False)
predictions = classifier_layer(x)

gradcam_model = tf.keras.Model(
    inputs=inputs,
    outputs=[conv_outputs, predictions]
)

print("RETINA AI Grad-CAM model ready!")


# ==================================================
# 4. IMAGE PREPROCESSING
# ==================================================

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read retinal image.")

    original = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        original,
        (IMG_SIZE, IMG_SIZE)
    )

    processed = tf.keras.applications.mobilenet_v2.preprocess_input(
        resized.astype(np.float32)
    )

    image_batch = np.expand_dims(
        processed,
        axis=0
    )

    return original, image_batch


# ==================================================
# 5. PREDICT DR GRADE
# ==================================================

def predict_image(image_batch):

    probabilities = model.predict(
        image_batch,
        verbose=0
    )[0]

    predicted_grade = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_grade] * 100
    )

    return predicted_grade, confidence, probabilities


# ==================================================
# 6. GENERATE GRAD-CAM
# ==================================================

def generate_gradcam(image_batch, predicted_grade):

    with tf.GradientTape() as tape:

        feature_maps, class_predictions = gradcam_model(
            image_batch,
            training=False
        )

        class_score = class_predictions[
            :, predicted_grade
        ]

    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:
        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
        )

    channel_weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    feature_maps = feature_maps[0]

    heatmap = tf.reduce_sum(
        feature_maps * channel_weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# ==================================================
# 7. SAVE GRAD-CAM IMAGES
# ==================================================

def save_gradcam_images(original, heatmap, file_id):

    heatmap = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    original_path = GRADCAM_DIR / f"{file_id}_original.png"
    heatmap_path = GRADCAM_DIR / f"{file_id}_heatmap.png"
    overlay_path = GRADCAM_DIR / f"{file_id}_overlay.png"

    cv2.imwrite(
        str(original_path),
        cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        str(heatmap_path),
        cv2.cvtColor(colored_heatmap, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        str(overlay_path),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )

    return original_path, heatmap_path, overlay_path


# ==================================================
# 8. GENERATE PDF SCREENING REPORT
# ==================================================

def generate_pdf_report(
    file_id,
    grade,
    confidence,
    probabilities,
    original_path,
    heatmap_path,
    overlay_path
):

    pdf_path = REPORT_DIR / (
        f"RETINA_AI_Report_{file_id}.pdf"
    )

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph(
            "RETINA AI - SCREENING REPORT",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "Explainable AI for Diabetic Retinopathy Screening",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 18))

    classification = (
        "Referable DR - Referral recommended"
        if grade >= 2
        else "Non-referable DR - Screening result"
    )

    result_data = [
        ["Screening Parameter", "Result"],
        ["Predicted DR Grade", str(grade)],
        ["Classification", GRADE_LABELS[grade]],
        ["Model Confidence", f"{confidence:.2f}%"],
        ["Screening Category", classification]
    ]

    result_table = Table(
        result_data,
        colWidths=[2.5 * inch, 3.5 * inch]
    )

    result_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#102b46")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(result_table)
    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Class Probabilities",
            styles["Heading2"]
        )
    )

    probability_data = [
        ["DR Grade", "Probability"]
    ]

    for index, probability in enumerate(probabilities):

        probability_data.append([
            GRADE_LABELS[index],
            f"{float(probability) * 100:.2f}%"
        ])

    probability_table = Table(
        probability_data,
        colWidths=[3 * inch, 3 * inch]
    )

    probability_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#078c83")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8)
        ])
    )

    story.append(probability_table)
    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Explainable AI - Grad-CAM Visualizations",
            styles["Heading2"]
        )
    )

    for caption, image_path in [
        ("Original Retinal Image", original_path),
        ("Grad-CAM Heatmap", heatmap_path),
        ("Grad-CAM Overlay", overlay_path)
    ]:

        story.append(Spacer(1, 10))

        story.append(
            Paragraph(caption, styles["Heading3"])
        )

        picture = PDFImage(
            str(image_path),
            width=3.5 * inch,
            height=2.3 * inch,
            kind="proportional"
        )

        picture.hAlign = "CENTER"

        story.append(picture)

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "<b>Research Disclaimer:</b> This is an experimental "
            "AI research prototype. Its output is not a clinical "
            "diagnosis and must not replace assessment by a "
            "qualified eye-care professional.",
            styles["Normal"]
        )
    )

    document.build(story)

    return pdf_path


# ==================================================
# 9. WEBSITE HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==================================================
# 10. PREDICTION API
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:

        return jsonify({
            "error": "No image uploaded."
        }), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:

        return jsonify({
            "error": "Please select an image."
        }), 400

    filename = secure_filename(
        uploaded_file.filename
    )

    extension = Path(filename).suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png"]:

        return jsonify({
            "error": "Only JPG and PNG images are supported."
        }), 400

    file_id = uuid.uuid4().hex[:12]

    upload_path = UPLOAD_DIR / f"{file_id}{extension}"

    try:

        uploaded_file.save(str(upload_path))

        original, image_batch = preprocess_image(
            upload_path
        )

        grade, confidence, probabilities = predict_image(
            image_batch
        )

        heatmap = generate_gradcam(
            image_batch,
            grade
        )

        original_path, heatmap_path, overlay_path = save_gradcam_images(
            original,
            heatmap,
            file_id
        )

        pdf_path = generate_pdf_report(
            file_id,
            grade,
            confidence,
            probabilities,
            original_path,
            heatmap_path,
            overlay_path
        )

        return jsonify({

            "grade": grade,

            "grade_label": GRADE_LABELS[grade],

            "confidence": round(confidence, 2),

            "probabilities": [
                float(value)
                for value in probabilities
            ],

            "gradcam_original": f"{file_id}_original.png",

            "gradcam_heatmap": f"{file_id}_heatmap.png",

            "gradcam_overlay": f"{file_id}_overlay.png",

            "report_url": f"/download-report/{file_id}"

        })

    except Exception:

        app.logger.exception(
            "RETINA AI prediction failed"
        )

        return jsonify({
            "error": "Image analysis failed. Check the Flask terminal."
        }), 500

    finally:

        if upload_path.exists():
            upload_path.unlink()


# ==================================================
# 11. SERVE GRAD-CAM IMAGES
# ==================================================

@app.route("/gradcam/<filename>")
def serve_gradcam(filename):

    return send_file(
        GRADCAM_DIR / Path(filename).name
    )


# ==================================================
# 12. DOWNLOAD PDF REPORT
# ==================================================

@app.route("/download-report/<file_id>")
def download_report(file_id):

    if not file_id.isalnum():

        return jsonify({
            "error": "Invalid report ID."
        }), 400

    pdf_path = REPORT_DIR / (
        f"RETINA_AI_Report_{file_id}.pdf"
    )

    if not pdf_path.exists():

        return jsonify({
            "error": "Report not found."
        }), 404

    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=f"RETINA_AI_Report_{file_id}.pdf"
    )


# ==================================================
# 13. FILE SIZE ERROR
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Image must be smaller than 15 MB."
    }), 413


# ==================================================
# 14. START FLASK SERVER
# ==================================================

if __name__ == "__main__":

    print("-----------------------------------")
    print("RETINA AI SCREENING PLATFORM")
    print("-----------------------------------")
    print("Model:", MODEL_PATH)
    print("Grad-CAM:", GRADCAM_DIR)
    print("Reports:", REPORT_DIR)

    app.run(
        debug=True,
        use_reloader=False
    )
