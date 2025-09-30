import os
from pathlib import Path
import base64
import tensorflow as tf
import numpy as np
import cv2
import json
from .img_preprocessing import preprocess_signature, extract_features
from .side_fn import EuclideanDistance, StackLayer, ReduceSum, SimilarityFromDistance
from .grad_cam import GuidedReLU, grad_cam, guided_grad_cam
from .visualize import visualize_hog

def load_model(name):
    BASE_DIR = Path(__file__).resolve()
    MODELS_DIR = BASE_DIR.parent.parent / "models"    # ../models/'
    json_files = list(MODELS_DIR.glob("*.json"))
    base_model = tf.keras.models.load_model(MODELS_DIR / f'{name}.keras', custom_objects={"EuclideanDistance": EuclideanDistance, "StackLayer": StackLayer, "ReduceSum": ReduceSum, "SimilarityFromDistance": SimilarityFromDistance}, safe_mode=False)
    left_grad_cam_model = tf.keras.models.load_model(MODELS_DIR / f'{name}_left_gradcam.keras', custom_objects={"EuclideanDistance": EuclideanDistance, "StackLayer": StackLayer, "ReduceSum": ReduceSum, "SimilarityFromDistance": SimilarityFromDistance}, safe_mode=False)
    right_grad_cam_model = tf.keras.models.load_model(MODELS_DIR / f'{name}_right_gradcam.keras', custom_objects={"EuclideanDistance": EuclideanDistance, "StackLayer": StackLayer, "ReduceSum": ReduceSum, "SimilarityFromDistance": SimilarityFromDistance}, safe_mode=False)
    guided_model = tf.keras.models.load_model(MODELS_DIR / f'{name}_guided.keras', custom_objects={"EuclideanDistance": EuclideanDistance, "StackLayer": StackLayer, "ReduceSum": ReduceSum, "GuidedReLU": GuidedReLU, "SimilarityFromDistance": SimilarityFromDistance}, safe_mode=False)
    target_file = MODELS_DIR / f"{name}_results.json"
    
    if target_file.exists():
        with open(target_file, "r", encoding="utf-8") as f:
            results = json.load(f)
        return base_model, left_grad_cam_model, right_grad_cam_model, guided_model, results
    else:
        raise FileNotFoundError(f"Nie znaleziono pliku: {target_file}")
    

def run_inference(model_name, left_image_bytes, right_image_bytes, grad_cam_intensity=1, cut_guided_backprop=False):
    # 1. Załaduj model
    base_model, left_grad_cam_model, right_grad_cam_model, guided_model, results = load_model(model_name)
    size_h = base_model.inputs[0].shape[1]
    size_w = base_model.inputs[0].shape[2]
    
    #2. Preprocessing
    left_img = preprocess_signature(left_image_bytes, target_size=(size_w, size_h), threshold=0.9)
    right_img = preprocess_signature(right_image_bytes, target_size=(size_w, size_h), threshold=0.9)
    
    inputs = extract_features(left_img, right_img, stack_features=True)

    gray_left = inputs['gray_left']
    gray_right = inputs['gray_right']
    edges_left = inputs['edges_left']
    edges_right = inputs['edges_right']
    left_mag = inputs['mag_left']
    right_mag = inputs['mag_right']
    left_orient = inputs['orient_left']
    right_orient = inputs['orient_right']
    left_hog = visualize_hog(inputs['hog_left'][0])
    right_hog = visualize_hog(inputs['hog_right'][0])
    left_fft = inputs['fft_left']
    right_fft = inputs['fft_right']

    #3. Inferencja
    similarity_score = base_model.predict(inputs)[0][0]
    left_gradcam_pos, _, _ = grad_cam(left_grad_cam_model, inputs, gray_left, mode='pos', alpha=0.5, threshold=grad_cam_intensity)
    right_gradcam_neg, _, _ = grad_cam(right_grad_cam_model, inputs, gray_right, mode='neg', alpha=0.5, threshold=grad_cam_intensity)
    left_grad_cam_neg, _, _ = grad_cam(left_grad_cam_model, inputs, gray_left, mode='neg', alpha=0.5, threshold=grad_cam_intensity)
    right_grad_cam_pos, _, _ = grad_cam(right_grad_cam_model, inputs, gray_right, mode='pos', alpha=0.5, threshold=grad_cam_intensity)
    left_guided_backprop = guided_grad_cam(left_grad_cam_model, guided_model, inputs, gray_left, edges_left, branch_index=0, mode='pos', cut=cut_guided_backprop, backprop=True)
    right_guided_backprop = guided_grad_cam(right_grad_cam_model, guided_model, inputs, gray_right, edges_right, branch_index=1, mode='pos', cut=cut_guided_backprop, backprop=True)
    left_guided_gradcam_pos = guided_grad_cam(left_grad_cam_model, guided_model, inputs, gray_left, edges_left, branch_index=0, mode='pos', cut=cut_guided_backprop, backprop=False)
    right_guided_gradcam_neg = guided_grad_cam(right_grad_cam_model, guided_model, inputs, gray_right, edges_right, branch_index=1, mode='neg', cut=cut_guided_backprop, backprop=False)
    left_guided_gradcam_neg = guided_grad_cam(left_grad_cam_model, guided_model, inputs, gray_left, edges_left, branch_index=0, mode='neg', cut=cut_guided_backprop, backprop=False)
    right_guided_gradcam_pos = guided_grad_cam(right_grad_cam_model, guided_model, inputs, gray_right, edges_right, branch_index=1, mode='pos', cut=cut_guided_backprop, backprop=False) 
        
    #4. Konwersja do base64
    gray_left = tensor_to_base64(gray_left[0])
    gray_right = tensor_to_base64(gray_right[0])
    edges_left = tensor_to_base64(edges_left[0])
    edges_right = tensor_to_base64(edges_right[0])
    mag_left = tensor_to_base64(left_mag[0])
    mag_right = tensor_to_base64(right_mag[0])
    orient_left = tensor_to_base64(left_orient[0])
    orient_right = tensor_to_base64(right_orient[0])
    hog_left = tensor_to_base64(left_hog)
    hog_right = tensor_to_base64(right_hog)
    fft_left = tensor_to_base64(left_fft[0])
    fft_right = tensor_to_base64(right_fft[0])

    right_gradcam_neg = tensor_to_base64(right_gradcam_neg)
    left_gradcam_pos = tensor_to_base64(left_gradcam_pos)
    left_grad_cam_neg = tensor_to_base64(left_grad_cam_neg)
    right_grad_cam_pos = tensor_to_base64(right_grad_cam_pos)
    left_guided_backprop = tensor_to_base64(left_guided_backprop)
    right_guided_backprop = tensor_to_base64(right_guided_backprop)
    left_guided_gradcam_pos = tensor_to_base64(left_guided_gradcam_pos)
    right_guided_gradcam_neg = tensor_to_base64(right_guided_gradcam_neg)
    left_guided_gradcam_neg = tensor_to_base64(left_guided_gradcam_neg)
    right_guided_gradcam_pos = tensor_to_base64(right_guided_gradcam_pos)
    
    #5. Zwróć wyniki
    response = {
        'gray_left': gray_left,
        'gray_right': gray_right,
        'edges_left': edges_left,
        'edges_right': edges_right,
        'mag_left': mag_left,
        'mag_right': mag_right,
        'orient_left': orient_left,
        'orient_right': orient_right,
        'hog_left': hog_left,
        'hog_right': hog_right,
        'fft_left': fft_left,
        'fft_right': fft_right,
        'similarity_score': similarity_score,
        'left_gradcam_pos': left_gradcam_pos,
        'right_gradcam_neg': right_gradcam_neg,
        'left_gradcam_neg': left_grad_cam_neg,
        'right_gradcam_pos': right_grad_cam_pos,
        'left_guided_backprop': left_guided_backprop,
        'right_guided_backprop': right_guided_backprop,
        'left_guided_gradcam_pos': left_guided_gradcam_pos,
        'right_guided_gradcam_neg': right_guided_gradcam_neg,
        'left_guided_gradcam_neg': left_guided_gradcam_neg,
        'right_guided_gradcam_pos': right_guided_gradcam_pos,
        'accuracy': results['accuracy'],
        'f1_score': results['f1_score'],
        'precision': results['precision'],
        'recall': results['recall'],
        'best_threshold': results['best_threshold'],
    }

    return response


def tensor_to_base64(img_tensor):
    # normalizacja do uint8
    img_tensor = tf.image.convert_image_dtype(img_tensor, dtype=tf.uint8)
    if img_tensor.shape[-1] == 1:
        img_tensor = tf.image.grayscale_to_rgb(img_tensor)

    img_bytes = tf.io.encode_png(img_tensor).numpy()
    return base64.b64encode(img_bytes).decode("utf-8")

def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)   # bum, dostajesz dict
    return data

def fft_to_image(img):
    # Załóżmy że img to grayscale 2D
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1e-8)

    # normalizacja
    magnitude = 255 * (magnitude / np.max(magnitude))
    magnitude = magnitude.astype(np.uint8)

    # grayscale → RGB
    return cv2.cvtColor(magnitude, cv2.COLOR_GRAY2RGB)