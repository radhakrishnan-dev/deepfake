import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def create_data_generators(data_dir, img_height=224, img_width=224, batch_size=32):
    """
    Creates training and validation data generators with data augmentation.
    Assumes data_dir contains 'train' and 'val' subdirectories, 
    each with 'real' and 'fake' class folders.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    # Advanced augmentation for training to prevent overfitting
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Only rescaling for validation/testing
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    try:
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(img_height, img_width),
            batch_size=batch_size,
            class_mode='binary',
            classes=['real', 'fake'] # 0 for real, 1 for fake
        )
        
        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=(img_height, img_width),
            batch_size=batch_size,
            class_mode='binary',
            classes=['real', 'fake']
        )
        return train_generator, val_generator
    except Exception as e:
        print(f"Error creating data generators: {str(e)}")
        print("Please ensure your dataset follows this structure:")
        print("data_dir/")
        print("  ├── train/")
        print("  │   ├── real/")
        print("  │   └── fake/")
        print("  └── val/")
        print("      ├── real/")
        print("      └── fake/")
        raise
