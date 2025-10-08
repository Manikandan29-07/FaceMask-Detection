# import os
# import numpy as np
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image
# from tensorflow.keras.preprocessing.image import ImageDataGenerator

# #path to the model
# model_path = 'FaceMask_Detection_Model.h5'
# dataset_directory = 'data'
# validation_directory = os.path.join(dataset_directory, 'test')

# # Load the model
# try :
#     model = load_model(model_path)
#     print("Model Loaded Loaded Successfully")
# except FileNotFoundError:
#     print(f"Error : The model file {model_path} was not found")
#     print("Make sure that the model is successfully trained and saved")
#     exit()
    
# # Set up the image parameters
# IMG_WIDTH = 224
# IMG_HEIGHT = 224
# BATCH_SIZE = 32

# validation_data_generator = ImageDataGenerator(rescale = 1./255)
# validation_generator = validation_data_generator.flow_from_directory(
#     validation_directory,
#     target_size = (IMG_WIDTH,IMG_HEIGHT),
#     batch_size = BATCH_SIZE,
#     class_mode = 'categorical',
#     shuffle = False   # Do not shuffle the validation data
# )

# # Evaluating the model on validation data
# print('________MODEL EVALUATION_______')
# loss, accuracy = model.evaluate(validation_generator, verbose = 1)
# print(f"Final Validation Loss : {loss:.4f}")
# print(f"Final Validation Accuracy : {accuracy:.4f}")




import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Assuming test_generator is imported from data_preprocessor.py
# If not, you'll need to re-initialize the test_generator here with shuffle=False
# Example import:
from data_preprocessor import test_generator 


# --- 1. Load the trained model ---
MODEL_PATH = 'FaceMask_Detection_Model.h5' 
try:
    model = load_model(MODEL_PATH)
    print(f"Successfully loaded model from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- 2. Predict on the entire test set ---
print("Generating predictions on the test dataset...")
# Predict returns a matrix of probabilities (num_samples, 3)
predictions = model.predict(test_generator, verbose=1)

# Get the actual class indices for the test data
true_classes = test_generator.classes 

# Get the predicted class indices by taking the max probability index
predicted_classes = np.argmax(predictions, axis=1)

# --- 3. Get Class Labels (CRITICAL for interpretation) ---
# The class_indices attribute of the generator provides the name -> index map
# We reverse this to get index -> name map for the report
label_map = test_generator.class_indices 
class_labels = list(label_map.keys()) # ['correct', 'incorrect', 'unmasked'] (or similar)
print(f"Class Indices: {label_map}")


# --- 4. Generate Classification Report (Precision, Recall, F1) ---
report = classification_report(
    true_classes, 
    predicted_classes, 
    target_names=class_labels,
    digits=4 # Displaying 4 decimal places for precision
)
print("\n--- CLASSIFICATION REPORT ---\n", report)


# --- 5. Generate Confusion Matrix (Visual Error Breakdown) ---
matrix = confusion_matrix(true_classes, predicted_classes)
print("\n--- CONFUSION MATRIX ---\n", matrix)

# Optional: Visualize the matrix