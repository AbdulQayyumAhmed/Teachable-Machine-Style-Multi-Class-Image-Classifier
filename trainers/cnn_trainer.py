import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import numpy as np
from pathlib import Path

def build_simple_cnn(input_shape, n_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

class StreamlitCallback(tf.keras.callbacks.Callback):
    def __init__(self, update_fn):
        super().__init__()
        self.update_fn = update_fn  # function(epoch, logs) -> None

    def on_epoch_end(self, epoch, logs=None):
        if self.update_fn:
            self.update_fn(epoch, logs or {})

def train_cnn(X, y, class_names, out_dir='models', epochs=30, batch_size=32, update_fn=None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Data augmentation generator for training data
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # For validation data, only rescaling
    val_datagen = ImageDataGenerator()

    # Flow training images in batches using generator
    train_generator = train_datagen.flow(
        X_train, y_train,
        batch_size=batch_size,
        shuffle=True
    )

    val_generator = val_datagen.flow(
        X_val, y_val,
        batch_size=batch_size,
        shuffle=False
    )

    model = build_simple_cnn(input_shape=X.shape[1:], n_classes=len(class_names))
    cb = StreamlitCallback(update_fn)

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=epochs,
        callbacks=[cb, early_stop, reduce_lr],
        verbose=1
    )

    model.save(Path(out_dir) / 'cnn_model.h5')

    eval_res = model.evaluate(val_generator, verbose=0)
    return {'model': model, 'history': history.history, 'val_loss': eval_res[0], 'val_acc': eval_res[1]}
