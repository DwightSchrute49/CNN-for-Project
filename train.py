# Dogs vs Cats CNN with Data Augmentation (GFG Style)

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Step 1: Data Augmentation + Rescaling
train_datagen = ImageDataGenerator(
    rescale=1./255,              # normalize pixel values
    rotation_range=40,           # rotate images
    width_shift_range=0.2,      # shift horizontally
    height_shift_range=0.2,     # shift vertically
    shear_range=0.2,            # shear transformation
    zoom_range=0.2,             # zoom in/out
    horizontal_flip=True,       # flip images
    fill_mode='nearest'         # fill missing pixels
)

# Step 2: Load dataset
train_generator = train_datagen.flow_from_directory(
    'PetImages',                # path to dataset folder
    target_size=(150, 150),    # resize images
    batch_size=32,
    class_mode='binary'        # binary classification
)

# Step 3: Build CNN model
model = tf.keras.models.Sequential([

    # First Convolution Layer
    tf.keras.layers.Conv2D(16, (3,3), activation='relu', input_shape=(150,150,3)),
    tf.keras.layers.MaxPooling2D(2,2),

    # Second Convolution Layer
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    # Third Convolution Layer
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    # Flatten layer
    tf.keras.layers.Flatten(),

    # Dense hidden layer
    tf.keras.layers.Dense(512, activation='relu'),

    # Output layer (Binary Classification)
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Step 4: Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Step 5: Show model summary
model.summary()

# Step 6: Train model
model.fit(
    train_generator,
    steps_per_epoch=100,
    epochs=5
)

# Step 7: Save model
model.save("dogs_vs_cats_model.h5")

print("Training completed and model saved.")