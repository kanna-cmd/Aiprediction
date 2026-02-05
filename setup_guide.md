# 🛠️ Setup Guide: Pneumonia Detection System

Hello! Follow these simple steps to run your Final Year Project on any Windows laptop.

## Prerequisite: Install Python
Make sure you have Python installed. Open terminal and check:
```powershell
python --version
```

---

## Step 1: Create a Virtual Environment (Optional but Recommended)
This keeps your project clean.
```powershell
# 1. Create the environment named 'venv'
python -m venv venv

# 2. Activate it
.\venv\Scripts\Activate
```
*(You should see `(venv)` at the start of your terminal line)*

---

## Step 2: Install Dependencies
Install all the required libraries (TensorFlow, Streamlit, etc) using the provided file.
```powershell
pip install -r requirements.txt
```

---

## Step 3: Organize Your Files
Make sure your folder looks like this:
```text
Project_Folder/
├── dataset/                   # Your downloaded X-ray images
├── models/                    # Place the trained model files here
│   ├── best_svm_rbf.pkl
│   ├── scaler.pkl
│   └── pca.pkl
├── src/                       # Source code folder
│   ├── app.py
│   ├── train_model_advanced.py
│   └── ...
```

---

## Step 4: Run the Application
Now, launch the Doctor's Dashboard!
```powershell
streamlit run src/app.py
```
A browser window will open automatically.

---

## Troubleshooting
**Error: "No module named tensorflow"**
- Solution: You forgot to activate the venv. Run `.\venv\Scripts\Activate` and try again.

**Error: "Model not found"**
- Solution: Make sure `models/` folder exists and has the `.pkl` files inside.

**Good luck!** 🚀
