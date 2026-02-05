import os
import cv2
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATASET_DIR = "dataset/chest_xray" # Update this path for Colab (e.g., "/content/dataset/chest_xray")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODELS_DIR = "models"
IMG_SIZE = (300, 300) # EfficientNetB3 native size
BATCH_SIZE = 32
RANDOM_STATE = 42

os.makedirs(MODELS_DIR, exist_ok=True)

def load_data_generator(directory, augment=False):
    """
    Creates validation-split generators or augmented generators.
    For feature extraction, we typically need raw images, but augmentation helps robustness.
    Strategy: We will load ALL data into memory for SVM training if RAM permits (Colab High-RAM).
    """
    print(f"[INFO] Loading data from {directory}...")
    images = []
    labels = []
    
    classes = ["NORMAL", "PNEUMONIA"]
    
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(directory, class_name)
        if not os.path.exists(class_dir):
            print(f"[WARNING] Directory not found: {class_dir}")
            continue
            
        print(f"   Processing {class_name}...")
        for filename in os.listdir(class_dir):
            if filename.startswith('.'): continue # Skip mac hidden
            
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, filename)
                try:
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, IMG_SIZE)
                    images.append(img)
                    labels.append(label_idx)
                except Exception as e:
                    pass
    
    return np.array(images), np.array(labels)

def get_feature_extractor():
    """EfficientNetB3 (frozen) for deep feature extraction"""
    print("[INFO] Loading EfficientNetB3 Pre-trained Model...")
    base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=(300, 300, 3), pooling='avg')
    return base_model

def augment_data(images, labels):
    """
    Applies augmentation manually to increase dataset size.
    Simple version: returns original + horizontal flips.
    Reliable for doubling dataset size efficiently.
    """
    print("[INFO] Augmenting data (Horizontal Flips)...")
    aug_images = []
    aug_labels = []
    
    for img, label in zip(images, labels):
        # Original
        aug_images.append(img)
        aug_labels.append(label)
        
        # Flip (only for Pneumonia class to balance? Or both?)
        # Let's flip all to be safe and robust.
        flipped = cv2.flip(img, 1)
        aug_images.append(flipped)
        aug_labels.append(label)
        
    return np.array(aug_images), np.array(aug_labels)

def main():
    print("=== STARTING ADVANCED TRAINING PIPELINE ===")
    
    # 1. Load Data
    X_train, y_train = load_data_generator(TRAIN_DIR)
    X_test, y_test = load_data_generator(TEST_DIR)
    
    if len(X_train) == 0:
        print("Error: No data found.")
        return

    # 2. Augmentation (Optional - can skip if RAM issue)
    # X_train, y_train = augment_data(X_train, y_train) 
    print(f"Training Samples: {len(X_train)}")

    # 3. Feature Extraction
    extractor = get_feature_extractor()
    
    print("[INFO] Extracting Features (Training)...")
    X_train_pre = preprocess_input(X_train)
    features_train = extractor.predict(X_train_pre, batch_size=BATCH_SIZE, verbose=1)
    
    print("[INFO] Extracting Features (Test)...")
    X_test_pre = preprocess_input(X_test)
    features_test = extractor.predict(X_test_pre, batch_size=BATCH_SIZE, verbose=1)
    
    # Clear memory of raw images
    del X_train, X_test, X_train_pre, X_test_pre
    import gc
    gc.collect()

    # 4. Scaling (StandardScaler)
    print("\n[INFO] Scaling Features...")
    scaler = StandardScaler()
    features_train_scaled = scaler.fit_transform(features_train)
    features_test_scaled = scaler.transform(features_test)
    
    # Save Scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

    # 5. PCA Dimensionality Reduction
    print(f"\n[INFO] Applying PCA (1536 -> 300 components)...")
    pca = PCA(n_components=300, random_state=RANDOM_STATE)
    features_train_pca = pca.fit_transform(features_train_scaled)
    features_test_pca = pca.transform(features_test_scaled)
    
    print(f"Explained Variance Ratio: {sum(pca.explained_variance_ratio_):.4f}")
    # Save PCA
    joblib.dump(pca, os.path.join(MODELS_DIR, 'pca.pkl'))

    # 6. Grid Search SVM Training
    print("\n[INFO] Tuning SVM Hyperparameters (GridSearchCV)...")
    
    # Define Parameter Grid
    param_grid = {
        'C': [0.1, 1, 10, 100], 
        'gamma': ['scale', 0.001, 0.01, 0.1, 1],
        'kernel': ['rbf']
    }
    
    grid = GridSearchCV(SVC(probability=True, random_state=RANDOM_STATE), param_grid, refit=True, verbose=2, cv=3, n_jobs=-1)
    grid.fit(features_train_pca, y_train)
    
    print(f"\nBest Parameters: {grid.best_params_}")
    best_svm = grid.best_estimator_
    
    # Save Best Model
    joblib.dump(best_svm, os.path.join(MODELS_DIR, 'best_svm_rbf.pkl'))

    # 7. Evaluation
    print("\n=== FINAL EVALUATION ===")
    y_pred = best_svm.predict(features_test_pca)
    y_prob = best_svm.predict_proba(features_test_pca)[:, 1] # Probability for ROC
    
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"ROC-AUC: {roc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["NORMAL", "PNEUMONIA"]))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    
    # Save Metrics text
    with open("models/metrics.txt", "w") as f:
        f.write(f"Accuracy: {acc}\nROC-AUC: {roc}\n")

if __name__ == "__main__":
    main()
