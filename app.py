import os
import io
import base64
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras import backend as K

# ==================== CONFIGURACIÓN ====================

app = Flask(__name__)
CORS(app)  # Permite solicitudes desde Angular (localhost:4200)

# Limpia sesión de Keras/TensorFlow
K.clear_session()

# ==================== MÉTRICAS PERSONALIZADAS ====================

def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1.0 - K.epsilon())
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    dice = (2. * intersection + smooth) / (union + smooth)
    return tf.reduce_mean(1 - dice)

def dice_ce_loss(y_true, y_pred):
    ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return tf.reduce_mean(ce) + dice

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

# ==================== MODELO ====================

# Carga el modelo DeepLab con las métricas personalizadas
deeplab_model = tf.keras.models.load_model(
    "deeplabv3plus_modelofinal.h5",
    custom_objects={
        'dice_ce_loss': dice_ce_loss,
        'dice_coef': dice_coef
    },
    compile=False
)

# ==================== CONSTANTES ====================

class_labels = {
    0: "Fondo",
    1: "Cow-tongue",
    2: "Dandelion",
    3: "Kikuyo",
    4: "Other",
    5: "Potato"
}

colormap = np.array([
    [0, 0, 0],        # Fondo
    [254, 0, 0],      # Cow-tongue
    [0, 255, 1],    # Dandelion
    [0, 0, 254],      # Kikuyo
    [255, 255, 1],      # Other
    [255, 0, 254],    # Potato
], dtype=np.uint8)

# ==================== FUNCIONES ====================

def procesar_por_parches(model, image_pil, tile_size=128, stride=128):
    image_np = np.array(image_pil)
    h, w, _ = image_np.shape
    num_classes = 6

    prediction_map = np.zeros((h, w, num_classes), dtype=np.float32)
    count_map = np.zeros((h, w, 1), dtype=np.float32)

    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            patch = image_np[y:y + tile_size, x:x + tile_size]
            patch = patch / 255.0
            patch = np.expand_dims(patch, axis=0).astype(np.float32)

            pred = model.predict(patch, verbose=0)[0]  # (128, 128, 6)

            prediction_map[y:y + tile_size, x:x + tile_size, :] += pred
            count_map[y:y + tile_size, x:x + tile_size, :] += 1

    count_map[count_map == 0] = 1
    prediction_map /= count_map

    final_mask = np.argmax(prediction_map, axis=-1).astype(np.uint8)
    return final_mask

def mask_to_colored_image(mask):
    rgb_mask = colormap[mask]
    return Image.fromarray(rgb_mask)

def count_classes(mask):
    total_pixels = mask.size
    unique, counts = np.unique(mask, return_counts=True)

    result = {}
    for k, v in zip(unique, counts):
        nombre_clase = class_labels[int(k)]
        result[nombre_clase] = {
            "pixeles": int(v),
            "porcentaje": round((v / total_pixels) * 100, 2)
        }

    return result

# ==================== ENDPOINT ====================

@app.route('/predict-deeplab', methods=['POST'])
def predict_segmentacion():
    if 'image' not in request.files:
        return jsonify({'error': 'No se ha proporcionado ninguna imagen'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Archivo vacío'}), 400

    try:
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((5504, 3712), Image.BILINEAR)  # 🔁 Resize con interpolación bilineal
        mask = procesar_por_parches(deeplab_model, image)
        class_summary = count_classes(mask)
        vis_image = mask_to_colored_image(mask)

        buffered = io.BytesIO()
        vis_image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        return jsonify({
            "mascara_imagen": img_base64,
            "porcentajes": class_summary
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500
import time

@app.route('/predict-deeplab-tile', methods=['POST'])
def predict_segmentacion_tile():
    """Endpoint para imágenes ya normalizadas de 128x128 (RGB)."""
    if 'image' not in request.files:
        return jsonify({'error': 'No se ha proporcionado ninguna imagen'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Archivo vacío'}), 400

    try:
        # Leer y validar tamaño
        image = Image.open(file.stream).convert("RGB")
        w, h = image.size
        if (w, h) != (128, 128):
            return jsonify({
                'error': 'Dimensión inválida',
                'detalle': f'Tamaño recibido: {w}x{h}. Este endpoint acepta solo 128x128. '
                           'Para imágenes más grandes, use /upload/full o /predict-deeplab.'
            }), 400

        # Preprocesamiento
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)  # (1,128,128,3)

        # Inferencia y cronometraje
        t0 = time.perf_counter()
        pred = deeplab_model.predict(arr, verbose=0)[0]  # (128,128,6)
        t1 = time.perf_counter()
        inference_ms = (t1 - t0) * 1000.0

        # Máscara y visualización
        mask = np.argmax(pred, axis=-1).astype(np.uint8)  # (128,128)
        vis_image = mask_to_colored_image(mask)

        # Porcentajes por clase
        class_summary = count_classes(mask)

        # Serializar imagen colorizada (PNG → base64)
        buffered = io.BytesIO()
        vis_image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        return jsonify({
            "mascara_imagen": img_base64,
            "porcentajes": class_summary,
            "tile_shape": [int(h), int(w)],
            "inference_ms": round(inference_ms, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== MAIN ====================

if __name__ == '__main__':
    app.run(debug=True)
