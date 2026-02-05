# Pneumonia Detection System 🫁

## Quick Start Guide

### 1. Create & Activate Virtual Environment (Recommended)
It's best to keep libraries separate to avoid conflicts.
**Windows:**
```powershell
# Create the environment
python -m venv venv

# Activate it
.\venv\Scripts\Activate
```
*You should see (venv) at the start of your command line now.*

### 2. Install Dependencies
Run this command inside the activated environment:
```bash
pip install -r requirements.txt
```

### 2. Check Dataset
Ensure your dataset is present at:
`dataset/chest_xray/`
It should have `train` and `test` folders inside.

### 3. Training the Model (Advanced - Recommended)
The "Pro" pipeline uses EfficientNetB3, PCA, and GridSearch. This is heavy for a laptop.
**We recommend using Google Colab's Free GPU:**

1.  Upload `dataset` folder and `src/train_model_advanced.py` to Google Drive or Colab.
2.  Install dependencies in Colab:
    ```python
    !pip install tensorflow scikit-learn opencv-python matplotlib joblib
    ```
3.  Run the training script:
    ```python
    !python src/train_model_advanced.py
    ```
4.  **Download results:** Copy the `models/` folder (containing `best_svm_rbf.pkl`, `pca.pkl`, `scaler.pkl`) back to your local project folder.

### 4. Running the Dashboard
Once you have the model files in `models/`, run:
```powershell
streamlit run src/app.py
```
The app will open in your browser automatically.

### 5. Project Documents
- **Guide**: Read `project_guide.md` for a full explanation of how it works.
- **Viva/Evaluation**: Check `vivaguide.md` for PPT outline and Q&A.
