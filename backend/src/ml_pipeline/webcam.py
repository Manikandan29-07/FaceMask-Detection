import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os

# --- Configuration & Paths ---
# Ensure your model file is in the root directory (or update the path)
MODEL_PATH = 'FaceMask_Detection_Model.h5' 

# Download 'haarcascade_frontalface_default.xml' and place it in the same directory.
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml' 

# Model Constants
INPUT_SIZE = (224, 224) 

# Map the class indices to labels and BGR colors
# Indices: 0='correct', 1='incorrect', 2='unmasked' (based on generator's alphabetical order)
CLASS_LABELS = {0: 'MASK: CORRECT (OK)', 1: 'MASK: INCORRECT (WARN)', 2: 'NO MASK! (ALERT)'}
ALERT_COLORS = {0: (0, 255, 0), 1: (0, 255, 255), 2: (0, 0, 255)} # BGR: (Green, Yellow, Red)

def preprocess_face(face_image):
    """Resizes and normalizes the detected face image for the VGG16 model."""
    # Resize to the VGG16 input shape
    face_resized = cv2.resize(face_image, INPUT_SIZE)
    
    # Convert to float and Normalize (0-255 to 0-1)
    face_normalized = face_resized.astype("float32") / 255.0
    
    # Expand dimensions for the model: (1, 224, 224, 3)
    face_final = np.expand_dims(face_normalized, axis=0)
    
    return face_final

def run_live_detection():
    """Initializes the model, Haar Cascade, and runs the webcam detection loop."""
    # 1. Load Model and Haar Cascade
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"ERROR: Could not load Keras model. Ensure '{MODEL_PATH}' exists. Error: {e}")
        return

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if face_cascade.empty():
        print(f"ERROR: Could not load Haar Cascade XML from {HAAR_CASCADE_PATH}. Check path.")
        return

    # 2. Initialize Webcam Capture
    cap = cv2.VideoCapture(0) # 0 is usually the default camera
    
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check camera connection or index.")
        return

    print("Live detection started. Press 'q' to exit.")

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        # Flip the frame horizontally for a natural 'mirror' view
        frame = cv2.flip(frame, 1)

        # Convert the frame to grayscale for Haar Cascade (it's faster)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 3. Detect Faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(80, 80) # Minimum face size to detect
        )

        # 4. Process each detected face
        for (x, y, w, h) in faces:
            # --- Crop Face and Preprocess ---
            # Extract the face region (ROI)
            face_roi = frame[y:y + h, x:x + w]
            
            # Check if ROI is valid (prevents errors from partial frame cuts)
            if face_roi.size == 0:
                continue

            input_tensor = preprocess_face(face_roi)
            
            # --- Predict ---
            predictions = model.predict(input_tensor, verbose=0)[0]
            
            # Get the highest probability class
            predicted_index = np.argmax(predictions)
            label = CLASS_LABELS[predicted_index]
            color = ALERT_COLORS[predicted_index]
            confidence = predictions[predicted_index] * 100

            # --- 5. Live Alert Display (OpenCV Drawing) ---
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Format and position text (e.g., 'NO MASK! (ALERT): 99.8%')
            text = f"{label} ({confidence:.1f}%)"
            
            # Calculate text size and position for a clean display (optional but recommended)
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = x
            text_y = y - 10 if y > 25 else y + 25
            
            # Draw colored background rectangle for text
            cv2.rectangle(frame, (x, y - text_size[1] - 10), (x + text_size[0] + 10, y), color, -1)
            
            # Put the prediction text on the frame
            cv2.putText(
                frame, 
                text, 
                (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (0, 0, 0), # Black text for contrast
                2
            )

        # 6. Display the resulting frame
        cv2.imshow('Face Mask Live Alert System', frame)

        # Exit loop by pressing 'q'
        if cv2.waitKey(1) == ord('q'):
            break

    # 7. Release resources
    cap.release()
    cv2.destroyAllWindows()


# --- Main Execution Block ---
if __name__ == '__main__':
    run_live_detection()