import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("dogs_vs_cats_model.h5")

# Load and preprocess image
img_path = "dog_test.jpg"  # change filename if needed

img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)

# normalize (same as training)
img_array = img_array / 255.0

# add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

print("Raw prediction value:", prediction[0][0])

# Interpret result
if prediction[0][0] > 0.5:
    print("Prediction: DOG")
else:
    print("Prediction: CAT")