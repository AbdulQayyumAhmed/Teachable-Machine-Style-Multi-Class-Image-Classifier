# inference/predict.py
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from pathlib import Path

def load_sklearn_models(models_dir='models'):
    models = {}
    if Path(models_dir, 'logistic_regression.pkl').exists():
        models['logistic'] = joblib.load(Path(models_dir, 'logistic_regression.pkl'))
    if Path(models_dir, 'random_forest.pkl').exists():
        models['rf'] = joblib.load(Path(models_dir, 'random_forest.pkl'))
    return models

def load_cnn_model(models_dir='models'):
    p = Path(models_dir)/'cnn_model.h5'
    if p.exists():
        return load_model(str(p))
    return None

def load_mobilenet(models_dir='models'):
    p = Path(models_dir) / "mobilenet_model.h5"
    if p.exists():
        return load_model(str(p))
    return None

def predict_all(image_arr, class_names, models_dir='models'):
    """
    image_arr:  HxWxC normalized [0,1]
    class_names: list of class names in order used during training
    returns dict with predictions and probabilities
    """
    results = {}
    # sklearn: flatten
    X_flat = image_arr.reshape(1, -1)
    sk = load_sklearn_models(models_dir)
    for name, m in sk.items():
        probs = m.predict_proba(X_flat)[0]
        pred_idx = int(m.predict(X_flat)[0])
        results[name] = {'pred': class_names[pred_idx], 'probs': probs, 'pred_idx': pred_idx}

        # MobileNetV2
    mobile = load_mobilenet(models_dir)
    if mobile is not None:
        img_for_mobile = preprocess_input(np.expand_dims(image_arr * 255.0, 0).astype(np.uint8))
        probs = mobile.predict(np.expand_dims(image_arr, 0))[0]
        pred_idx = int(np.argmax(probs))
        results['mobilenet'] = {
            'pred': class_names[pred_idx],
            'probs': probs,
            'pred_idx': pred_idx
        }

    # cnn
    cnn = load_cnn_model(models_dir)
    if cnn is not None:
        probs = cnn.predict(np.expand_dims(image_arr, 0))[0]
        pred_idx = int(np.argmax(probs))
        results['cnn'] = {'pred': class_names[pred_idx], 'probs': probs, 'pred_idx': pred_idx}
    return results
