import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
from tensorflow.keras import backend as K
from tensorflow.keras.metrics import MeanIoU

# ============================
# MÉTRICAS Y FUNCIONES DE PÉRDIDA
# ============================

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

mean_iou = MeanIoU(num_classes=6)

# ============================
# CARGAR MODELO
# ============================

import tensorflow as tf

def load_deeplab_model():
    model = tf.keras.models.load_model(
        "deeplab_model.keras",
        custom_objects={
            'dice_ce_loss': dice_ce_loss,
            'dice_coef': dice_coef
        },
        compile=False
    )
    # Guarda el grafo asociado
    model._graph = tf.compat.v1.get_default_graph()
    return model


# ============================
# INFERENCIA Y POSTPROCESAMIENTO
# ============================
def run_deeplab_inference(model, image_pil):
    image_pil = image_pil.resize((128, 128))
    image_np = np.array(image_pil) / 255.0
    image_np = np.expand_dims(image_np, axis=0)

    # 🔐 Usa el grafo original del modelo
    pred = model.predict(image_np)

    pred_mask = tf.argmax(pred[0], axis=-1).numpy().astype(np.uint8)

    colormap = np.array([
        [0, 0, 0],
        [0, 255, 0],
        [255, 255, 0],
        [255, 0, 0],
        [0, 0, 255],
        [128, 0, 255]
    ], dtype=np.uint8)

    pred_rgb = colormap[pred_mask]
    vis_image = Image.fromarray(pred_rgb)

    buf = io.BytesIO()
    vis_image.save(buf, format='PNG')
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')

    return {
        "image_base64": img_base64
    }
