import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(train_dir, test_dir, target_size=(48,48), batch_size=64):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        color_mode='grayscale',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        color_mode='grayscale',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    return train_generator, test_generator