# Image Classification System (Logistic Regression + Randomforest + CNN)

This project is an end-to-end **image classification application** built using **Python, TensorFlow, and Scikit-Learn**. It allows users to upload images, trains multiple models, and predicts the correct class based on the uploaded image.

---

## 📌 Features

### **1. Data Loading & Preprocessing**
- Images are automatically loaded from folders (one folder = one class).
- All images are resized to **128×128**.
- Converted to **NumPy arrays** and normalized to **0–1**.

### **2. Model Training**
The project trains **three types of models**:

#### ✔ Logistic Regression (Sklearn)  
#### ✔ Random Forest (Sklearn)  
#### ✔ Custom CNN (TensorFlow)

Each model is trained on the same dataset, evaluated, and saved in the `models/` directory.

---

## 📌 Project Structure
```
project/
│── data/                # Dataset (folders per class)
│── models/              # Saved models (.pkl / .h5)
│── utils/               # Image loading + preprocessing
│── trainers/            # Training scripts (Sklearn + CNN)
│── inference/           # Prediction script
│── app.py / ui/         # Streamlit web interface
```

---

## 📌 Training Process

### **SkLearn Models**
- Images → Flatten → Train/Test split  
- Logistic Regression & Random Forest are trained  
- Reports: accuracy, confusion matrix, classification report  

### **CNN Model**
- Augmentation (rotation, flip, zoom)
- EarlyStopping + ReduceLROnPlateau  
- Model saved as **cnn_model.h5**

---

## 📌 Prediction Workflow
1. User uploads an image  
2. Image is resized + normalized  
3. All models predict:
   - Logistic Regression  
   - Random Forest  
   - CNN  
4. Results displayed with:
   - Predicted class  
   - Confidence scores  

---

## 📌 Tech Stack
- Python  
- TensorFlow / Keras  
- Scikit-Learn  
- NumPy  
- Streamlit  
- Pillow  

---

## 📌 How to Run

### **1. Install Requirements**
```
pip install -r requirements.txt
```

### **2. Train Models**
```
python train.py
```

### **3. Run App**
```
streamlit run app.py
```

---

## 📌 Output
- Trained models stored in **/models**
- Streamlit interface shows:
  - Prediction results
  - Probability distribution
  - Preview of uploaded image

---

If you'd like, I can also create:
✔ Long detailed ReadMe  
✔ Perfect markdown for GitHub  
✔ Assignment report PDF  
✔ Proj
