import os
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ---------------------------
# SETTINGS
# ---------------------------
train_data_dir = r"C:\Users\prath\PycharmProjects\AR_CULTURE_LENS\dataset"  # <-- replace with your dataset folder
img_size = (224, 224)
batch_size = 16
epochs = 15
model_save_path = "monument_model_best.h5"

# ---------------------------
# DATA GENERATORS
# ---------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=img_size,
    batch_size=batch_size,\
    class_mode='categorical',
    subset='validation'
)

# ---------------------------
# MODEL SETUP
# ---------------------------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True

# Optional: Freeze earlier layers
for layer in base_model.layers[:-50]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

# ---------------------------
# CALLBACKS
# ---------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    model_save_path,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ---------------------------
# TRAIN MODEL
# ---------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# ---------------------------
# SAVE FINAL MODEL AND CLASS INDICES
# ---------------------------
model.save("monument_model_final.h5")
with open("class_indices.pkl", "wb") as f:
    pickle.dump(train_generator.class_indices, f)

print("✅ Training complete.")
print(f"🏆 Best model saved as: {model_save_path}")
print(f"📄 Class indices saved as: class_indices.pkl")
