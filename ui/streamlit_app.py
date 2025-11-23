import sys
import os

# Add project root to PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ui/streamlit_app.py
import streamlit as st
import os
from utils.data_utils import is_allowed_file, save_uploaded_image, validate_image_bytes, load_dataset, load_image
from trainers import sk_trainer, cnn_trainer
from inference import predict as infer
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
import joblib
from pathlib import Path

# Config
DATA_DIR = 'data'
MODELS_DIR = 'models'
MIN_IMAGES_PER_CLASS = 5
IMAGE_SIZE = (128, 128)

st.set_page_config(page_title="Teachable Machine - Streamlit", layout='wide')

st.title("Teachable Machine — Streamlit (Logistic, RandomForest, CNN)")

# Sidebar: class creation & uploading
st.sidebar.header("Dataset Manager")

with st.sidebar.expander("Create / Add Class"):
    new_class = st.text_input("New class name")
    uploaded_files = st.file_uploader("Upload images for this class (multiple)", type=['png','jpg','jpeg'], accept_multiple_files=True)
    if st.button("Save uploaded images"):
        if not new_class:
            st.error("Enter class name first.")
        else:
            saved = 0
            for f in uploaded_files:
                if not is_allowed_file(f.name):
                    st.warning(f"Skipped {f.name} - invalid format")
                    continue
                if not validate_image_bytes(f.getvalue()):
                    st.warning(f"Skipped {f.name} - file too large")
                    continue
                save_uploaded_image(f, new_class, out_dir=DATA_DIR)
                saved += 1
            st.success(f"Saved {saved} images to class '{new_class}'")

st.sidebar.markdown("---")
st.sidebar.header("Quick Capture")
with st.sidebar.expander("Capture from webcam"):
    cname = st.text_input("Class name for capture", key='cap_class')
    cam = st.camera_input("Capture image")
    if st.button("Save capture", key='save_cap'):
        if cam is None:
            st.error("No image captured.")
        elif not cname:
            st.error("Enter class name for capture.")
        else:
            save_uploaded_image(cam, cname, out_dir=DATA_DIR)
            st.success("Captured image saved.")

# Show classes and counts
st.header("Current dataset")
cols = st.columns(3)
class_dirs = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR,d))]) if os.path.exists(DATA_DIR) else []
for i, cls in enumerate(class_dirs):
    cnt = len(os.listdir(os.path.join(DATA_DIR, cls)))
    cols[i % 3].write(f"**{cls}** — {cnt} images")
st.write("Minimum images per class required for training:", MIN_IMAGES_PER_CLASS)

# Training section
st.header("Train models")
train_button = st.button("Start training (All models)")

if train_button:
    # Load dataset
    X, y, class_names = load_dataset(data_dir=DATA_DIR, size=IMAGE_SIZE)
    if len(class_names) < 2:
        st.error("Need at least 2 classes.")
    else:
        # check min images per class
        ok = True
        for idx, cls in enumerate(class_names):
            cnt = sum(1 for v in y if v == idx)
            if cnt < MIN_IMAGES_PER_CLASS:
                st.error(f"Class '{cls}' has {cnt} images — need at least {MIN_IMAGES_PER_CLASS}.")
                ok = False
        if ok:
            st.info("Training sklearn models (this may take some time depending on dataset size).")
            # Prepare X for sklearn: flatten in trainer
            with st.spinner("Training LogisticRegression and RandomForest..."):
                sk_results = sk_trainer.train_sklearn_models(X, y, out_dir=MODELS_DIR)
            st.success("Sklearn models trained and saved.")

            st.info("Training CNN model...")
            # create placeholders for progress
            prog_bar = st.progress(0)
            status_text = st.empty()
            def update_fn(epoch, logs):
                # Called at end of epoch
                total_epochs = st.session_state.get('cnn_epochs', 25)
                prog = (epoch+1)/total_epochs
                prog_bar.progress(min(int(prog*100), 100))
                status_text.text(f"Epoch {epoch+1}: loss={logs.get('loss'):.4f}, acc={logs.get('accuracy'):.4f}")

            st.session_state['cnn_epochs'] = 30  # or ask user for value
            cnn_res = cnn_trainer.train_cnn(X, y, class_names, out_dir=MODELS_DIR, epochs=st.session_state['cnn_epochs'], update_fn=update_fn)
            st.success("CNN trained and saved.")

            # Display metrics
            st.header("Evaluation results")
            st.subheader("Logistic Regression")
            lr = sk_results['logistic']
            st.write("Accuracy:", lr['accuracy'])
            st.write("Classification report (per-class):")
            st.json(lr['report'])
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay(lr['confusion_matrix'], display_labels=class_names).plot(ax=ax)
            st.pyplot(fig)

            st.subheader("Random Forest")
            rf = sk_results['rf']
            st.write("Accuracy:", rf['accuracy'])
            st.json(rf['report'])
            fig2, ax2 = plt.subplots()
            ConfusionMatrixDisplay(rf['confusion_matrix'], display_labels=class_names).plot(ax=ax2)
            st.pyplot(fig2)

            st.subheader("CNN")
            st.write(f"Validation accuracy: {cnn_res['val_acc']:.4f}")
            st.write("Training history:")
            st.line_chart({
                'loss': cnn_res['history']['loss'],
                'val_loss': cnn_res['history'].get('val_loss', [])
            })
            st.line_chart({
                'accuracy': cnn_res['history']['accuracy'],
                'val_accuracy': cnn_res['history'].get('val_accuracy', [])
            })

# Prediction / Inference section
st.header("Predict (Upload or Webcam)")
col1, col2 = st.columns(2)

with col1:
    img_file = st.file_uploader("Upload an image to predict", type=['png','jpg','jpeg'])
    if img_file:
        path = save_uploaded_image(img_file, '__tmp__', out_dir='data')  # temp save
        img_arr = load_image(path, size=IMAGE_SIZE)
        st.image(img_arr, caption='Input image', use_column_width=True)
        # load class names from data folder
        _, _, class_names = load_dataset(data_dir=DATA_DIR, size=IMAGE_SIZE)
        preds = infer.predict_all(img_arr, class_names, models_dir=MODELS_DIR)
        st.write("Predictions:")
        for k, v in preds.items():
            st.markdown(f"**{k.upper()}** predicted: **{v['pred']}** (top prob {max(v['probs']):.3f})")
        # cleanup
        try:
            os.remove(path)
        except:
            pass


with col2:
    cam_img = st.camera_input("Or capture from webcam")
    if cam_img:
        p = save_uploaded_image(cam_img, '__tmp__', out_dir='data')
        img_arr = load_image(p, size=IMAGE_SIZE)
        st.image(img_arr, caption='Captured image', use_column_width=True)
        _, _, class_names = load_dataset(data_dir=DATA_DIR, size=IMAGE_SIZE)
        preds = infer.predict_all(img_arr, class_names, models_dir=MODELS_DIR)
        for k, v in preds.items():
            st.markdown(f"**{k.upper()}** predicted: **{v['pred']}** (top prob {max(v['probs']):.3f})")
        try:
            os.remove(p)
        except:
            pass

st.markdown("---")
st.write("Models are saved to `models/` and dataset folders are under `data/`.")
