import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import argparse
from dataset_utils import create_data_generators

def build_model(img_height=224, img_width=224):
    """Builds a MobileNetV2 based binary classifier."""
    # Load MobileNetV2 without the top dense layers
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=(img_height, img_width, 3)
    )
    
    # Freeze the base model layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x) # Binary classification: 0 (Real) or 1 (Fake)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    return model, base_model

def train(data_dir, model_save_path, epochs=20, batch_size=32):
    print(f"Starting training pipeline...")
    train_gen, val_gen = create_data_generators(data_dir, batch_size=batch_size)
    
    model, base_model = build_model()
    
    # Setup Callbacks
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Phase 1: Train only top layers (feature extraction)
    print("Phase 1: Training top layers (base MobileNetV2 frozen)...")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2,
        callbacks=callbacks
    )
    
    # Phase 2: Fine-tuning
    print("Phase 2: Fine-tuning (unfreezing top 20 layers of base model)...")
    base_model.trainable = True
    # Freeze all layers except the last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
        
    # Recompile with a lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2,
        callbacks=callbacks
    )
    
    print(f"Training complete. Best model saved to {model_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deepfake CNN Model")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset containing train/ and val/ folders')
    parser.add_argument('--model_save_path', type=str, default='../models/deepfake_cnn.h5', help='Path to save the output .h5 model')
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    
    train(args.data_dir, args.model_save_path, args.epochs)
