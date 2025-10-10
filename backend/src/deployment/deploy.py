
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import cv2 # Now should work after venv fix
import numpy as np
import shutil 
from pathlib import Path
from tensorflow.keras.models import load_model

# --- Global Configuration ---
# Use Path objects for better OS compatibility and join them correctly

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml_pipeline" / "FaceMask_Detection_Model.h5" 

INPUT_SIZE = (224, 224)
CLASS_LABELS = {0:'CORRECT MASK', 1:'INCORRECT MASK', 2:'UNMASKED'}
# Define BGR colors as tuples, and convert to HEX for frontend compatibility
ALERT_COLORS_HEX = {
    0: {"name": "Green", "hex": "#00FF00"},  # Correct Mask
    1: {"name": "Yellow", "hex": "#FFFF00"}, # Incorrect Mask
    2: {"name": "Red", "hex": "#FF0000"}   # Unmasked
}

# --- Global Model Loading (CRITICAL for performance) ---
global model
try:
    print(f"DEBUG: Attempting to load model from: {MODEL_PATH}") # <-- ADD THIS LINE
    model = load_model(MODEL_PATH)
    print("Mask Detection Model Loaded Successfully (Global)")
except Exception as e:
    # Print the specific error that Keras raised
    print(f"FATAL ERROR: Could not load model from {MODEL_PATH}. Specific Error: {e}") # <-- MODIFY THIS LINE
    model = None 


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"]
)

# Image upload directory (for temporary storage)
UPLOAD_DIR = Path('upload')
UPLOAD_DIR.mkdir(exist_ok=True)


# --- Core Classification Logic (uses globally loaded model) ---
# NOTE: This function currently assumes the image array contains ONLY a face.
def classify_image_array(image_array):
    if model is None:
        return "Model Unavailable", 0.0, None 

    # 1. Resize and Normalize
    image_resized = cv2.resize(image_array, INPUT_SIZE)
    image_normalized = image_resized.astype("float32") / 255.0
    image_final = np.expand_dims(image_normalized, axis=0) # (1, 224, 224, 3)
    
    # 2. Predict
    predictions = model.predict(image_final, verbose=0)[0]      #Predictions :  [0.41449663 0.0121145  0.5733889 ] - looks like this
    # print("Predictions : ",predictions)           
    # 3. Determine result
    predicted_index = np.argmax(predictions)                # Take the index of the high probability value , here it takes 2
    
    # FIXED: Dictionary lookup using []
    label_text = CLASS_LABELS[predicted_index] 
    color_data = ALERT_COLORS_HEX[predicted_index]
    confidence = predictions[predicted_index] * 100
    
    return label_text, confidence, color_data


@app.post('/predict') # FIXED: Endpoint URL
async def predict_handler(
    file: UploadFile = File(...),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")
    
    # --- 1. Read file content directly into NumPy array ---
    contents = await file.read()
    np_array = np.frombuffer(contents, np.uint8)
    image_array = cv2.imdecode(np_array, cv2.IMREAD_COLOR) # Decode to OpenCV format

    if image_array is None:
         raise HTTPException(status_code=400, detail="Could not decode image file. Check format.")

    # --- 2. Classification ---
    label, confidence, color_data = classify_image_array(image_array)
    
    
    # Convert confidence and index to native Python types
    confidence = float(round(confidence,2))
    predicted_index = int(np.argmax(
        model.predict(np.expand_dims(cv2.resize(image_array, INPUT_SIZE).astype("float32") / 255.0, axis=0))[0]
    ))
    
    # --- 3. Return JSON Response ---
    return JSONResponse(content={
        "label": label,
        "confidence": confidence,
        "color": color_data['hex'], # Return HEX for frontend styling
        "color_name": color_data['name'],
        "predicted_index": predicted_index
    })
    
@app.get('/')
async def root():
    """Returns a simple status message for the root URL."""
    return {
        "message": "FastAPI Mask Detection API is running!",
        "version": "1.0",
        "model_status": "Loaded" if model is not None else "Error (Check logs)"
    }