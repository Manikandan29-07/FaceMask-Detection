import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os

# --- Configuration ---
# Update this path to the actual location of your model
MODEL_PATH = 'FaceMask_Detection_Model.h5' 

INPUT_SIZE = (224, 224) 


CLASS_LABELS = {0: 'CORRECT MASK', 1: 'INCORRECT MASK', 2: 'UNMASKED'}
ALERT_COLORS = {0: (0, 255, 0), 1: (0, 255, 255), 2: (0, 0, 255)} # BGR (Green, Yellow, Red)

def load_and_preprocess_image(image_path):
    """Loads, resizes, and normalizes a single image for the VGG16 model."""
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return None, None
    
    # Load image using OpenCV (BGR format)
    image = cv2.imread(image_path)
    
    # Resize to the VGG16 input shape
    image_resized = cv2.resize(image, INPUT_SIZE)
    
    # Normalize pixel values (0-255 to 0-1)
    image_normalized = image_resized.astype("float32") / 255.0
    
    # Expand dimensions to create a batch size of 1 (1, 224, 224, 3)
    image_final = np.expand_dims(image_normalized, axis=0)
    
    return image_final, image

def classify_single_image(input_tensor, original_image):
    """Loads model, makes prediction, and displays the result."""
    try:
        # Load the trained model
        model = load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"ERROR: Could not load model. Did you run train.py? Error: {e}")
        return

    # Make prediction (returns probabilities for the 3 classes)
    predictions = model.predict(input_tensor)[0]
    
    # Determine the predicted class index (0, 1, or 2)
    predicted_index = np.argmax(predictions)
    
    # Get the label and color
    label = CLASS_LABELS[predicted_index]
    color = ALERT_COLORS[predicted_index]
    confidence = predictions[predicted_index] * 100

    # --- Display Result ---
    text = f"{label}: {confidence:.2f}%"
    
    # Ensure original_image is resized for visibility, if it was very small
    display_image = cv2.resize(original_image, (400, 400))
    
    # Put the prediction text on the image
    cv2.putText(
        display_image, 
        text, 
        (10, 30), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.8, 
        color, 
        2
    )
    
    # Display the image with the prediction
    cv2.imshow("Mask Compliance Prediction", display_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("\n--- Prediction Results ---")
    print(f"Image Path: {IMAGE_PATH}")
    print(f"Predicted Class: {label}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Raw Probabilities: {predictions}")


# --- Main Execution ---
if __name__ == '__main__':
    
    IMAGE_PATH = r"C:\Users\aoman\Downloads\1759926630597.jpg"
    # 1. Load and prepare data
    preprocessed_img, original_img = load_and_preprocess_image(IMAGE_PATH)
    
    if preprocessed_img is not None:
        # 2. Classify and display
        classify_single_image(preprocessed_img, original_img)