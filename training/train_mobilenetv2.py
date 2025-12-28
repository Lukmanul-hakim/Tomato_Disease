import os
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================================================
# 1. PATH DATASET
# =========================================================
BASE_DIR = os.path.join(
    "Dataset",
    "TomatoDataset",
    "tomato_disease_ready"
)

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR   = os.path.join(BASE_DIR, "validation")
TEST_DIR  = os.path.join(BASE_DIR, "test")

# =========================================================
# 2. PARAMETER DASAR (CPU FRIENDLY)
# =========================================================
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 30   # maksimum, akan dihentikan early stopping

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "tomato_mobilenetv2_checkpoint.h5")

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# 3. PREPROCESSING & DATA AUGMENTATION
# =========================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(
    rescale=1./255
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_generator = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes

print("Classes:", train_generator.class_indices)
print("Number of classes:", NUM_CLASSES)

# =========================================================
# 4. BUILD / LOAD MODEL
# =========================================================
if os.path.exists(MODEL_PATH):
    print("\n[INFO] Loading model from checkpoint...")
    model = load_model(MODEL_PATH)
    initial_epoch = 0
else:
    print("\n[INFO] Building new MobileNetV2 model...")

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False  # freeze base model

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    initial_epoch = 0

model.summary()

# =========================================================
# 5. CALLBACKS: EARLY STOPPING + CHECKPOINT
# =========================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# =========================================================
# 6. TRAINING
# =========================================================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    initial_epoch=initial_epoch,
    callbacks=[early_stop, checkpoint]
)

# =========================================================
# 7. EVALUATION
# =========================================================
print("\n[INFO] Evaluating model on test set...")
test_loss, test_acc = model.evaluate(test_generator)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# =========================================================
# 8. SAVE FINAL MODEL
# =========================================================
final_model_path = os.path.join(MODEL_DIR, "tomato_mobilenetv2_final.h5")
model.save(final_model_path)
print(f"\n[INFO] Final model saved to: {final_model_path}")
