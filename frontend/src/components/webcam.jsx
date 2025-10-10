import React, { useState, useRef, useEffect, useCallback } from "react";
import Webcam from "react-webcam";
import axios from "axios";

// --- Configuration ---
const API_URL = "http://127.0.0.1:8000/predict";
const CAPTURE_INTERVAL_MS = 500; // Time between sending frames to the API
const videoConstraints = {
  width: 400,
  height: 400,
  facingMode: "user",
};

const INITIAL_STATE = {
  label: "Awaiting Frame...",
  confidence: 0,
  color: "#808080", // Gray initial color
};

const WebcamClassifier = () => {
  const webcamRef = useRef(null);
  const [prediction, setPrediction] = useState(INITIAL_STATE);
  const [status, setStatus] = useState("Connecting to API...");

  // Function to capture the image from the webcam and send it to FastAPI
  const captureAndSend = useCallback(async () => {
    // 1. Capture the image as a Base64 string
    const imageSrc = webcamRef.current.getScreenshot();
    if (!imageSrc) return;

    // 2. Convert Base64 image to a File object for multipart/form-data
    try {
      const blob = await fetch(imageSrc).then((res) => res.blob());
      const file = new File([blob], "frame.jpeg", { type: "image/jpeg" });

      const formData = new FormData();
      formData.append("file", file);

      setStatus("Processing...");

      // 3. Send the image to the FastAPI endpoint
      const response = await axios.post(API_URL, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      // 4. Update the prediction state from the JSON response
      const data = response.data;
      setPrediction({
        label: data.label,
        confidence: data.confidence,
        color: data.color,
      });
      setStatus("Live");
    } catch (error) {
      console.error("API Error:", error);
      setStatus("API ERROR: Server/Model Issue");
      setPrediction(INITIAL_STATE);
    }
  }, [webcamRef]);

  // Set up the recurring interval for frame capture
  useEffect(() => {
    const interval = setInterval(captureAndSend, CAPTURE_INTERVAL_MS);

    // Cleanup function: clears the interval when the component unmounts
    return () => clearInterval(interval);
  }, [captureAndSend]);

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        padding: "20px",
        fontFamily: "Arial, sans-serif",
      }}
    >
      <h1>Face Mask Compliance Dashboard</h1>

      <Webcam
        audio={false}
        ref={webcamRef}
        screenshotFormat="image/jpeg"
        videoConstraints={videoConstraints}
        // Dynamic border color based on prediction
        style={{
          borderRadius: "15px",
          border: `8px solid ${prediction.color}`,
          boxShadow: `0 0 20px ${prediction.color}`,
        }}
      />

      <div
        style={{
          marginTop: "30px",
          padding: "15px 30px",
          backgroundColor: prediction.color,
          color: prediction.color === "#FFFF00" ? "#000000" : "#FFFFFF", // Black text for yellow background
          borderRadius: "10px",
          fontSize: "1.8em",
          fontWeight: "bold",
          minWidth: "350px",
          textAlign: "center",
        }}
      >
        {status === "Live" ? prediction.label : status}
      </div>
      {status === "Live" && (
        <p style={{ marginTop: "10px", fontSize: "1.2em" }}>
          Confidence: {prediction.confidence.toFixed(2)}%
        </p>
      )}
    </div>
  );
};

export default WebcamClassifier;
