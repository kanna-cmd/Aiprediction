import os
import cv2
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Configuration
DATASET_DIR = "dataset\chest_xray"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODELS_DIR = "models"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

def load_data(directory):
    """
    Loads images and labels from the dataset directory.
    Assumes structure: directory/NORMAL and directory/PNEUMONIA
    Returns: numpy array of images, numpy array of labels, and file paths
    """
    print(f"[INFO] Loading data from {directory}...")
    images = []
    labels = []
    filepaths = []
    
    classes = ["NORMAL", "PNEUMONIA"]
    
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(directory, class_name)
        if not os.path.exists(class_dir):
            print(f"[WARNING] Directory not found: {class_dir}")
            continue
            
        for filename in os.listdir(class_dir):
            # Skip hidden files and macOS metadata files (starting with .)
            if filename.startswith('.'):
                continue
                
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, filename)
                
                # Load and preprocess image
                try:
                    img = image.load_img(img_path, target_size=IMG_SIZE)
                    img_array = image.img_to_array(img)
                    images.append(img_array)
                    labels.append(label_idx)
                    filepaths.append(img_path)
                except Exception as e:
                    print(f"[ERROR] Failed to load {img_path}: {e}")
                    
    print(f"[INFO] Loaded {len(images)} images.")
    return np.array(images), np.array(labels), filepaths

def get_feature_extractor():
    """
    Returns the EfficientNetB0 model without the top layer,
    configured for feature extraction.
    """
    print("[INFO] Loading EfficientNetB0 model...")
    # Use global average pooling to get a 1D vector for each image
    base_model = EfficientNetB0(weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3))
    return base_model

def extract_features(model, images):
    """
    Extracts features using the pre-trained model.
    """
    print("[INFO] Preprocessing images...")
    # EfficientNet specific preprocessing
    preprocessed_images = preprocess_input(images)
    
    print("[INFO] Extracting features...")
    features = model.predict(preprocessed_images, batch_size=BATCH_SIZE, verbose=1)
    return features

def main():
    # 1. Load Data
    print("--- STEP 1: LOADING DATA ---")
    X_train_raw, y_train, _ = load_data(TRAIN_DIR)
    X_test_raw, y_test, _ = load_data(TEST_DIR)
    
    if len(X_train_raw) == 0:
        print("[ERROR] No training data found. Check dataset path.")
        return

    # 2. Feature Extraction
    print("\n--- STEP 2: FEATURE EXTRACTION ---")
    feature_extractor = get_feature_extractor()
    
    X_train_features = extract_features(feature_extractor, X_train_raw)
    X_test_features = extract_features(feature_extractor, X_test_raw)
    
    print(f"Training features shape: {X_train_features.shape}")
    print(f"Testing features shape: {X_test_features.shape}")

    # 3. Train SVM
    print("\n--- STEP 3: TRAINING SVM CLASSIFIER ---")
    svm_model = LinearSVC(max_iter=5000, random_state=42)
    svm_model.fit(X_train_features, y_train)
    
    # 4. Evaluate
    print("\n--- STEP 4: EVALUATION ---")
    train_acc = svm_model.score(X_train_features, y_train)
    test_acc = svm_model.score(X_test_features, y_test)
    
    print(f"Training Accuracy: {train_acc * 100:.2f}%")
    print(f"Testing Accuracy: {test_acc * 100:.2f}%")
    
    y_pred = svm_model.predict(X_test_features)
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["NORMAL", "PNEUMONIA"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # 5. Save Models
    print("\n--- STEP 5: SAVING MODELS ---")
    
    # Save SVM model
    svm_path = os.path.join(MODELS_DIR, "svm_classifier.pkl")
    joblib.dump(svm_model, svm_path)
    print(f"SVM model saved to {svm_path}")
    
    # Save the feature extractor (EfficientNet) doesn't strictly need saving if we just reload 'imagenet'
    # but for offline usage, we can save the model architecture/weights if desired. 
    # For now, we rely on reloading code.

if __name__ == "__main__":
    main()
