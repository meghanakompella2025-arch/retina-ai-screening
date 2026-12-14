
import tensorflow as tf
import numpy as np
import cv2
import uuid

from pathlib import Path

# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "retina_ai_final.keras"

GRADCAM_DIR = PROJECT_DIR / "outputs" / "gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224

GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

# Access model layers
augmentation_layer = model.layers[1]
base_model = model.layers[2]
pooling_layer = model.layers[3]
dropout_layer = model.layers[4]
classifier_layer = model.layers[5]

# Build Grad-CAM model
inputs = model.input

x = augmentation_layer(inputs, training=False)

conv_outputs = base_model(x, training=False)

x = pooling_layer(conv_outputs)
x = dropout_layer(x, training=False)
predictions = classifier_layer(x)

gradcam_model = tf.keras.Model(
    inputs=inputs,
    outputs=[conv_outputs, predictions]
)


# --------------------------------
# GENERATE GRAD-CAM
# --------------------------------

def generate_gradcam(image_path, image_id):

    original = cv2.imread(str(image_path))

    if original is None:
        raise ValueError("Unable to read retinal image.")

    original = cv2.cvtColor(
        original, cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        original, (IMG_SIZE, IMG_SIZE)
    )

    processed = tf.keras.applications.mobilenet_v2.preprocess_input(
        resized.astype(np.float32)
    )

    input_image = np.expand_dims(processed, axis=0)

    # Calculate gradients
    with tf.GradientTape() as tape:

        conv_features, predictions = gradcam_model(
            input_image, training=False
        )

        predicted_class = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score, conv_features
    )

    # Calculate channel importance
    pooled_gradients = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_features = conv_features[0]

    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    # Resize heatmap to original image size
    heatmap = cv2.resize(
        heatmap,
        (original.shape[1], original.shape[0])
    )

    # Convert heatmap to colour
    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Create overlay
    overlay = cv2.addWeighted(
        original, 0.6,
        colored_heatmap, 0.4,
        0
    )

    # Save images
    original_name = f"{image_id}_original.png"
    heatmap_name = f"{image_id}_heatmap.png"
    overlay_name = f"{image_id}_overlay.png"

    cv2.imwrite(
        str(GRADCAM_DIR / original_name),
        cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        str(GRADCAM_DIR / heatmap_name),
        cv2.cvtColor(colored_heatmap, cv2.COLOR_RGB2BGR)
    )

    cv2.imwrite(
        str(GRADCAM_DIR / overlay_name),
        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )

    return {
        "gradcam_original": original_name,
        "gradcam_heatmap": heatmap_name,
        "gradcam_overlay": overlay_name
    }


# --------------------------------
# MAIN PREDICTION FUNCTION
# --------------------------------

def predict_retinal_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read retinal image.")

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image, (IMG_SIZE, IMG_SIZE)
    )

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image.astype(np.float32)
    )

    image = np.expand_dims(image, axis=0)

    # Predict DR grade
    probabilities = model.predict(
        image, verbose=0
    )[0]

    predicted_grade = int(np.argmax(probabilities))

    confidence = float(
        probabilities[predicted_grade]
    )

    # Generate unique ID for output images
    image_id = uuid.uuid4().hex

    # Generate Grad-CAM images
    gradcam_files = generate_gradcam(
        image_path, image_id
    )

    return {
        "grade": predicted_grade,
        "grade_label": GRADE_LABELS[predicted_grade],
        "confidence": round(confidence * 100, 2),
        "probabilities": probabilities.tolist(),
        **gradcam_files
    }
