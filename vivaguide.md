# Student Evaluation Documentation

## 1. PPT Slide Outline (12-15 Slides)

**Slide 1: Title Slide**
- Project Title
- Student Name, ID, Guide Name
- College Logo

**Slide 2: Introduction**
- Problem: Pneumonia is deadly if not detected early. Manual X-ray reading is slow and prone to error.
- Solution: AI system to assist doctors with instant, accurate detection and explanation.

**Slide 3: Literature Survey**
- Briefly mention 2-3 existing papers (e.g., "Rajpurkar et al. used CheXNet but it was a black box").
- Gap: Lack of "Explainability" in older models. Doctors don't trust black boxes.

**Slide 4: Objectives**
- High accuracy using Deep Learning.
- **Explainability** using Grad-CAM.
- User-friendly Dashboard for doctors.
- Automated Reporting.

**Slide 5: Methodology (Block Diagram)**
- Show the System Architecture diagram here.
- Explain the flow: Image -> EfficientNet -> SVM -> Output.

**Slide 6: Dataset Details**
- Source: Paul Mooney (Kaggle).
- Classes: Normal vs. Pneumonia.
- Sample images of both classes.

**Slide 7: Feature Extraction (EfficientNetB0)**
- Why EfficientNet? Lightweight, fast, high accuracy.
- Explain Transfer Learning concept simply.

**Slide 8: Advanced Tech Stack (Why we are Pro)**
- **Feature Extractor:** Switched from EfficientNetB0 to **EfficientNetB3** (Deeper, more accurate).
- **Dimensionality Reduction:** Used **PCA (Principal Component Analysis)**.
    - *Why?* EfficientNet gives 1,536 features per image. That's too much. PCA reduces this to the top 300 most important features, making the model faster and preventing overfitting.
- **Classifier:** SVM with **RBF Kernel**.
    - *Why?* Linear SVM draws a straight line. RBF (Radial Basis Function) draws a curved, complex boundary. Medical data is rarely "linear", so RBF captures the nuance better.

**Slide 9: Architecture Diagram**
- Input -> Data Augmentation -> EfficientNetB3 -> StandardScaler -> PCA (300) -> RBF SVM -> Output.

**Slide 10: Explainability (Grad-CAM)**
- Heatmap generated from the last convolutional layer of EfficientNetB3.
- Red regions = High probability of Pneumonia.

**Slide 11: Implementation & Tools**
- Python, TensorFlow, Streamlit.
- Snapshots of the code snippets.

**Slide 12: Real Results & Analysis (Advanced Model)**
- **Training Accuracy:** ~99% (Feature Extractor frozen, SVM tuned)
- **Testing Accuracy:** **85.90%** (Significant improvement over basic model).
- **ROC-AUC Score:** **0.9472** (Excellent discrimination power).
- **Key Metric:** Pneumonia Recall is **0.99 (99%)**.
    - We detected **388 out of 390** pneumonia cases.
    - Only 2 missed cases (False Negatives). This makes the system extremely safe for screening.
- **Confusion Matrix:**
    - Normal classified correctly: 148
    - Pneumonia classified correctly: 388

**Slide 12: Demo Screenshots**
- Screenshots of the Streamlit Dashboard.
- Snapshot of the generated PDF report.

**Slide 13: Conclusion & Future Scope**
- Conclusion: Successfully built an accurate, explainable tool.
- Future: Mobile App, support for other diseases (Covid, TB).

**Slide 14: References**
- List papers and datasets used.

**Slide 15: Thank You**
- Q&A.

---

## 2. Viva Questions & Answers

**Q1: Why did you use EfficientNetB0 and not ResNet or VGG?**
**Answer:** EfficientNetB0 is much more lightweight and faster than VGG16 (which is very heavy) while providing better or comparable accuracy. It uses a compound scaling method that makes it very efficient for resource-constrained environments.

**Q2: Why did you use SVM instead of a Softmax Dense layer at the end?**
**Answer:** While Dense layers work well, SVMs are mathematically proven to find the optimal hyperplane max-margin separator. In many transfer learning cases, using a classical strong classifier like SVM on top of deep features yields slightly better generalization and robustness, especially with smaller datasets.

**Q3: What is Grad-CAM? How does it differ from CAM?**
**Answer:** Class Activation Mapping (CAM) requires a specific architecture (GAP layer directly fed to output). Grad-CAM (Gradient-weighted CAM) is a generalization that works with any CNN architecture by using the gradients of the target class flowing into the final convolutional layer to weigh the feature maps.

**Q4: What is Transfer Learning?**
**Answer:** It's using knowledge gained from solving one problem (identifying cats/dogs in ImageNet) and applying it to a different but related problem (X-rays). We use the pre-trained weights as a starting point so we don't need millions of X-rays to train from scratch.

**Q5: What is the F1-Score and why is it important specifically for this project?**
**Answer:** In medical diagnosis, datasets are often imbalanced (more sick people or more healthy people). Accuracy can be misleading. F1-Score balances Precision and Recall, ensuring we aren't just guessing the majority class. Specifically, high **Recall** is vital because we can't afford to tell a sick patient they are fine (False Negative).

---

## 3. Resume Project Description

**Project: Explainable AI Pneumonia Detection System (Advanced)**
*Technologies: Python, TensorFlow, EfficientNetB3, PCA, SVM (RBF), Streamlit, Grad-CAM.*
- Developed a high-precision medical diagnostic web system using **EfficientNetB3** for deep feature extraction.
- Engineered an advanced pipeline with **PCA (Principal Component Analysis)** for dimensionality reduction (1536 -> 300 features) and **RBF Kernel SVM** for non-linear classification, achieving **99% Recall** and **86% Accuracy**.
- Implemented **Explainable AI (XAI)** using **Grad-CAM** to visual heatmaps, increasing model transparency for doctors.
- Built a production-ready **Doctor’s Dashboard** with **Streamlit** including automated **PDF Report Generation**.
