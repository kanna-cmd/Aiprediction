# 📘 Final Year Project: Student Handbook
**Project Title:** Explainable AI-Based Pneumonia Detection System

---

## 1. How It Works (The Simple Workflow)
Imagine our project is a **"Digital Assistant for Doctors"**. Here is exactly what happens when you run the app:

1.  **Input (Upload):**
    *   The doctor uploads a Chest X-ray image (JPEG/PNG) on the dashboard.
    *   *System Action:* It resizes the image to 300x300 pixels.

2.  **Feature Extraction (The "Eyes"):**
    *   We use **EfficientNetB3**. It looks at the image and extracts 1,536 geometric features (shapes, patterns, infection spots).
    *   *Why?* It's smarter and more accurate than older models like VGG16.

3.  **Optimization (The "Filter"):**
    *   We use **PCA (Principal Component Analysis)**. It takes those 1,536 features and keeps only the **top 300 most important ones**.
    *   *Why?* It removes noise and makes the system super fast.

4.  **Decision Making (The "Brain"):**
    *   We use **SVM (Support Vector Machine) with RBF Kernel**. It analyzes the 300 features and decides: *"Is this Normal or Pneumonia?"*
    *   *Why?* SVM is very good at drawing a complex boundary between healthy and sick patients.

5.  **Explainability (The "Proof"):**
    *   We use **Grad-CAM**. It creates a **Heatmap** (flames/red spots) on the X-ray to show *where* the AI saw the infection.
    *   *Benefit:* Doctors don't just get a "Yes/No", they get visual proof.

6.  **Final Output:**
    *   The result is displayed with a **Confidence Score** (e.g., 98%).
    *   A **PDF Medical Report** is generated for the patient.

---

## 2. The "One-Liner" Summary
*(Say this if the External Examiner asks "What is your project in one sentence?")*

> "We built an AI-powered web system that helps doctors detect **Pneumonia** from X-rays instantly, explains the result using **Heatmaps** (XAI), and achieves **99% Recall** to ensure no sick patient is missed."

---

## 3. Viva Questions & Answers (Cheat Sheet)

### **Basic Questions**
**Q1: What is the main objective of your project?**
**Answer:** To build an automated system that assists doctors in detecting Pneumonia early from X-rays and provides visual explanations (heatmaps) so they can trust the AI.

**Q2: What technologies did you use?**
**Answer:** We used **Python** for coding, **EfficientNetB3** for feature extraction, **SVM** for classification, and **Streamlit** for the web dashboard.

**Q3: What is the source of your dataset?**
**Answer:** We used the **Kaggle Chest X-Ray Dataset** (by Paul Mooney), which contains about 5,800 images of Normal and Pneumonia cases.

**Q4: What is your system's accuracy?**
**Answer:** We achieved a **Test Accuracy of 86%**, but more importantly, a **Recall of 99%**, which means we catch almost every positive Pneumonia case (only 2 misses out of 390!).

### **Technical Questions**
**Q5: Why did you use EfficientNetB3 instead of CNN?**
**Answer:** EfficientNetB3 *is* a CNN, but a very advanced one. It uses "Compound Scaling" which makes it much more accurate and efficient than basic custom CNNs or heavy models like VGG16.

**Q6: What is the role of PCA in your project?**
**Answer:** PCA (Principal Component Analysis) reduces the data complexity. It compresses 1,536 features down to 300 features. This prevents the model from memorizing noise (overfitting) and speeds up training.

**Q7: Why did you choose SVM over a Softmax layer?**
**Answer:** For binary classification (Normal vs Pneumonia) with a limited dataset, SVMs often generalize better than a standard Deep Learning output layer because they find the "widest margin" (gap) between the classes.

**Q8: What is Grad-CAM?**
**Answer:** Gradient-weighted Class Activation Mapping. It looks at the final layer of the CNN to see which parts of the image were "hot" (active) and highlights them in Red to show the infection area.

**Q9: What is the RBF Kernel?**
**Answer:** Radial Basis Function. It allows the SVM to classify data that isn't linearly splittable (can't be separated by a straight line) by mapping it to a higher dimension.

### **Value & Future Scope**
**Q10: How is this useful for society?**
**Answer:** In rural areas where expert radiologists are scarce, this system can give a "Second Opinion" in seconds, helping doctors prioritize serious cases and save lives.

**Q11: What are the limitations?**
**Answer:** Currently, it only detects Pneumonia. It may get confused by other lung diseases like COVID-19 or Tuberculosis unless we retrain it with those datasets.

**Q12: What is your future scope?**
**Answer:** We plan to deploy this as a **Mobile App** for easy access in hospitals and expand the dataset to detect multiple lung diseases.
