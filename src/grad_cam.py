import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications.efficientnet import preprocess_input

def get_cam_model(model_name='efficientnetb3'):
    """
    Returns EfficientNet configured to return spatial features.
    For B0: (7, 7, 1280)
    For B3: (10, 10, 1536) (input 300x300)
    """
    if model_name.lower() == 'efficientnetb3':
        model = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=(300, 300, 3))
    else:
        model = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    return model

def generate_heatmap(image_preprocessed, cam_model, svm_model, target_size=(300, 300)):
    """
    Generates a Class Activation Map (CAM) heatmap.
    
    Args:
        image_preprocessed: Preprocessed image (1, H, W, 3)
        cam_model: EfficientNet model that outputs spatial features
        svm_model: Trained SVM model (Linear or RBF)
        target_size: Size to resize heatmap to (300, 300) for B3 or (224, 224) for B0
    
    Returns:
        heatmap: The generated heatmap RGB
    """
    # 1. Get spatial features from CNN
    # Shape B3: (1, 10, 10, 1536)
    features = cam_model.predict(image_preprocessed)
    
    # Remove batch dimension -> (10, 10, 1536)
    features = features[0]
    
    # 2. Get weights from SVM
    # Note: RBF SVMs don't have linear .coef_. 
    # For RBF, standard Grad-CAM is harder. 
    # TRICK: We will assume linear contribution for visualization OR use the Feature Vector directly if Linear.
    # If SVM is RBF, we cannot easily get weights. 
    # FALLBACK: If checking RBF, we might need a different approach or assume uniform weights for activation.
    # FOR THIS IMPLEMENTATION: We check if `coef_` exists. If not, we map the mean activation.
    
    if hasattr(svm_model, 'coef_'):
        weights = svm_model.coef_[0]
        # Calculate CAM: Dot product
        # Ensure weights match feature depth
        if len(weights) != features.shape[-1]:
             # If PCA was used, we cannot map back 300 weights to 1536 features easily without the PCA components.
             # This is a complexity trade-off.
             # SIMPLIFIED EXPLAINABILITY: High activation channels = Important.
             # We will just average the feature maps for a coarse heatmap if PCA is involved.
             cam_map = np.mean(features, axis=-1)
        else:
             cam_map = np.dot(features, weights)
    else:
        # RBF Kernel or PCA involved where we can't project back easily.
        # Fallback to Mean Activation (Where the network was most active)
        cam_map = np.mean(features, axis=-1)
    
    # 4. Process Heatmap
    # Normalize to 0-1
    cam_map = cam_map - np.min(cam_map)
    cam_map_max = np.max(cam_map)
    if cam_map_max != 0:
        cam_map = cam_map / cam_map_max
        
    # Resize to original image size
    cam_map = cv2.resize(cam_map, target_size)
    
    # Convert to standard heatmap format (0-255)
    cam_map = np.uint8(255 * cam_map)
    
    # Apply colormap
    heatmap = cv2.applyColorMap(cam_map, cv2.COLORMAP_JET)
    
    return heatmap

def overlay_heatmap(original_image, heatmap, alpha=0.4):
    """
    Overlays heatmap on original image.
    original_image: (224, 224, 3) RGB range 0-255
    heatmap: (224, 224, 3) RGB range 0-255
    """
    # Ensure formats match
    if original_image.dtype != np.uint8:
        original_image = np.uint8(original_image)
        
    # Combine
    superimposed_img = cv2.addWeighted(heatmap, alpha, original_image, 1 - alpha, 0)
    return superimposed_img
