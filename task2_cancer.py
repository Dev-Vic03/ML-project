"""
Task 2: Convolutional Neural Network (CNN) to Predict Cancer from Images
Framework: TensorFlow & Keras
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. SETUP PATHS & HYPERPARAMETERS
# -----------------------------------------------------------------------------
# Adjust DATASET_DIR to match where your Kaggle cancer dataset is saved/extracted
DATASET_DIR = 'data/organized_cancer_images'# Update this path as needed

# Reduced dimensions to prevent memory overflow (Segmentation Fault)
IMG_HEIGHT = 64   # Changed from 128 to 64
IMG_WIDTH = 64    # Changed from 128 to 64
BATCH_SIZE = 16   # Changed from 32 to 16
EPOCHS = 15

print("TensorFlow Version:", tf.__version__)

# Check GPU availability
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU Available: {gpus}")
else:
    print("No GPU detected. Running on CPU.")

# -----------------------------------------------------------------------------
# 2. LOAD & PREPROCESS DATASET
# -----------------------------------------------------------------------------
# Expected directory layout:
# data/cancer_images/
#   ├── 0 (or normal / benign)
#   └── 1 (or cancer / malignant)

if os.path.exists(DATASET_DIR):
    print(f" Loading images from '{DATASET_DIR}'...")
    
    # Load Training Split (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Load Validation Split (20%)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"Detected Classes: {class_names}")

    # Optimize data loading pipeline performance
# Remove .cache() if memory is low, keep prefetch
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(500).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
else:
    print(f"Warning: Directory '{DATASET_DIR}' not found.")
    print("Please ensure your Kaggle cancer dataset is extracted into 'data/cancer_images/'")

# -----------------------------------------------------------------------------
# 3. BUILD CONVOLUTIONAL NEURAL NETWORK (CNN) ARCHITECTURE
# -----------------------------------------------------------------------------
def build_cnn_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    model = models.Sequential([
        # Data Augmentation Layer (prevents overfitting)
        layers.RandomFlip("horizontal_and_vertical", input_shape=input_shape),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),

        # Rescaling pixel values from [0, 255] to [0, 1]
        layers.Rescaling(1.0 / 255),

        # 1st Convolutional Block
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # 2nd Convolutional Block
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # 3rd Convolutional Block
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Fully Connected (Dense) Layers
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),  # Regularization
        layers.Dense(1, activation='sigmoid')  # Binary classification output
    ])
    return model

model = build_cnn_model()

# -----------------------------------------------------------------------------
# 4. COMPILE MODEL
# -----------------------------------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# -----------------------------------------------------------------------------
# 5. TRAIN MODEL & EVALUATE
# -----------------------------------------------------------------------------
if os.path.exists(DATASET_DIR):
    print("Starting CNN Model Training...")
    
    callbacks = [
        # Stop training if validation loss doesn't improve for 5 consecutive epochs
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        # Reduce learning rate when learning plateaus
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-5)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Plot Accuracy and Loss Curves
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.tight_layout()
    plt.savefig('cnn_training_metrics.png')
    print("Training metrics saved as 'cnn_training_metrics.png'")

    # Save trained model
    model.save('cancer_detection_cnn_model.h5')
    print("Model saved as 'cancer_detection_cnn_model.h5'")
else:
    print(" Load your images into 'data/cancer_images' and re-run this script to start training.")