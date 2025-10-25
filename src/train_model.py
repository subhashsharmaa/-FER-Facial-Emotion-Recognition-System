from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from utils import load_data
import os

train_dir = '/Users/subhashsharma/Developer/python/FER system/dataset/train'
test_dir = '/Users/subhashsharma/Developer/python/FER system/dataset/test'

train_generator, test_generator = load_data(train_dir, test_dir)

# Build CNN model
model = Sequential([
    Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print(model.summary())

# Train model
history = model.fit(
    train_generator,
    epochs=25,
    validation_data=test_generator
)

# Save model
os.makedirs('../models', exist_ok=True)
model.save('../models/emotion_model.h5')
print("✅ Model saved as emotion_model.h5")