import matplotlib
matplotlib.use('Agg')  # Importar antes de pyplot
import matplotlib.pyplot as plt
import os
import sys
import numpy as np
import tensorflow as tf
print("🔍 Dispositivos disponibles:", tf.config.list_physical_devices())
from PIL import Image
import io
import base64
from mrcnn import model as modellib
from mrcnn import visualize
from mrcnn.config import Config
import uuid

# Variables globales para TensorFlow 1.x
graph = None
session = None

# Ruta local al código Mask R-CNN
sys.path.append(r'C:\Users\olive\Desktop\Tesis\Backend\mi_app\mrcnn')

class CustomConfig(Config):
    NAME = "object"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 2
    NUM_CLASSES = 1 + 5
    IMAGE_MIN_DIM = 128
    IMAGE_MAX_DIM = 128
    IMAGE_SHAPE = (128, 128, 3)
    STEPS_PER_EPOCH = 500
    VALIDATION_STEPS = 50
    BACKBONE = 'resnet50'
    TRAIN_ROIS_PER_IMAGE = 16
    MAX_GT_INSTANCES = 20
    POST_NMS_ROIS_INFERENCE = 100
    POST_NMS_ROIS_TRAINING = 200
   
class InferenceConfig(CustomConfig):
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    DETECTION_MIN_CONFIDENCE = 0.75
    DETECTION_NMS_THRESHOLD = 0.5

def load_model():
    global graph, session
    config = InferenceConfig()
    model = modellib.MaskRCNN(mode="inference", model_dir=".", config=config)
    model.load_weights("mask_rcnn_all.h5", by_name=True)
    model.keras_model._anchor_cache = {}
    graph = tf.compat.v1.get_default_graph()
    session = tf.compat.v1.keras.backend.get_session()
    return model

def run_inference(model, image_pil):
    global graph, session

    # Redimensiona forzadamente a 128x128 como espera el modelo
    image_pil = image_pil.convert("RGB").resize((128, 128))
    image_np = np.array(image_pil).astype(np.uint8)
    print(f"Processed image shape: {image_np.shape}, dtype: {image_np.dtype}")

    with graph.as_default():
        with session.as_default():
            try:
                print(f"Shape before detect: {image_np.shape}")
                result = model.detect([image_np], verbose=1)[0]
                print(f"Detection result: {result}")
            except Exception as e:
                return {'error': f"Error in model detection: {str(e)}"}

    if not result or 'scores' not in result or len(result['scores']) == 0:
        return {'error': 'Model did not detect any objects or returned empty results.'}

    detections = []
    try:
        scores = result['scores']
        class_ids = result['class_ids']
        rois = result['rois']
        for i in range(len(scores)):
            if scores[i] < 0.5:
                continue
            detections.append({
                'class_id': int(class_ids[i]),
                'score': float(scores[i]),
                'box': [int(b) for b in rois[i]],
            })
    except Exception as e:
        return {'error': f"Error parsing detection results: {str(e)}"}

    if not detections:
        return {'error': 'No objects detected in the image'}

    # Visualización
    try:
        class_names = ['BG', 'Cow-tongue', 'Dandelion', 'Kikuyo', 'Other', 'Potato']
        fig, ax = plt.subplots(1, figsize=(8, 8))
        print(f"Masks: {result['masks'].shape}")
        if result['masks'].shape[-1] > 0:
            print(f"Sample mask: {result['masks'][..., 0]}")
        else:
            print("No masks found in result")

        visualize.display_instances(
            image_np,
            result['rois'],
            result['masks'],
            result['class_ids'],
            class_names,
            result['scores'],
            ax=ax,
            show_mask=True,
            show_bbox=True,
            title="Predicción"
        )

        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        img_bytes = buf.read()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    except Exception as e:
        return {'error': f"Error in image visualization: {str(e)}"}

    # Guardar imagen local
    output_dir = os.path.join("static", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    filename = f"resultado_{uuid.uuid4().hex[:8]}.png"
    output_path = os.path.join(output_dir, filename)
    with open(output_path, "wb") as f:
        f.write(img_bytes)

    return {
        "detections": detections,
        "image_base64": img_base64,
        "image_html": f'<img src="data:image/png;base64,{img_base64}" alt="Resultado de detección" />',
        "image_file_path": output_path.replace("\\", "/")
    }
