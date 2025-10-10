// import React, { useState } from "react";
// import axios from "axios";

// // --- Configuration ---
// const API_URL = "http://127.0.0.1:8000/predict";

// const Uploader = () => {
//   const [selectedFile, setSelectedFile] = useState(null);
//   const [previewUrl, setPreviewUrl] = useState("");
//   const [prediction, setPrediction] = useState(null);
//   const [loading, setLoading] = useState(false);
//   const [error, setError] = useState(null);

//   // 1. Handle file selection and display preview
//   const handleFileChange = (event) => {
//     const file = event.target.files[0];
//     setSelectedFile(file);
//     setPrediction(null); // Reset prediction
//     setError(null);

//     // Create a URL for image preview
//     if (file) {
//       setPreviewUrl(URL.createObjectURL(file));
//     } else {
//       setPreviewUrl("");
//     }
//   };

//   // 2. Handle form submission (upload)
//   const handleUpload = async () => {
//     if (!selectedFile) {
//       setError("Please select an image file first.");
//       return;
//     }

//     setLoading(true);
//     setError(null);
//     setPrediction(null);

//     const formData = new FormData();
//     // The key 'file' must match the parameter name in your FastAPI endpoint: File(...),
//     formData.append("file", selectedFile);

//     try {
//       const response = await axios.post(API_URL, formData, {
//         headers: { "Content-Type": "multipart/form-data" },
//       });

//       setPrediction(response.data);
//     } catch (err) {
//       console.error(
//         "Upload Error:",
//         err.response ? err.response.data : err.message
//       );
//       setError("Failed to get prediction. Check console for details.");
//     } finally {
//       setLoading(false);
//     }
//   };

//   const getPredictionStyle = () => {
//     if (!prediction) return {};
//     return {
//       backgroundColor: prediction.color,
//       color: prediction.color === "#FFFF00" ? "#000000" : "#FFFFFF", // Black text for yellow
//       padding: "10px 20px",
//       borderRadius: "5px",
//       fontWeight: "bold",
//       fontSize: "1.2em",
//     };
//   };

//   return (
//     <div
//       style={{
//         padding: "20px",
//         maxWidth: "600px",
//         margin: "0 auto",
//         fontFamily: "Arial",
//       }}
//     >
//       <h2>Upload Image for Mask Compliance Check</h2>

//       <input
//         type="file"
//         accept="image/jpeg, image/png, image/jpg"
//         onChange={handleFileChange}
//         style={{ display: "block", marginBottom: "15px" }}
//       />

//       <button
//         onClick={handleUpload}
//         disabled={!selectedFile || loading}
//         style={{
//           padding: "10px 20px",
//           backgroundColor: "#4CAF50",
//           color: "white",
//           border: "none",
//           borderRadius: "5px",
//           cursor: "pointer",
//         }}
//       >
//         {loading ? "Processing..." : "Analyze Image"}
//       </button>

//       {error && (
//         <p style={{ color: "red", marginTop: "10px" }}>Error: {error}</p>
//       )}

//       {/* Image Preview */}
//       {previewUrl && (
//         <div
//           style={{
//             marginTop: "20px",
//             border: "1px solid #ccc",
//             padding: "10px",
//             borderRadius: "5px",
//           }}
//         >
//           <h3>Image Preview:</h3>
//           <img
//             src={previewUrl}
//             alt="Preview"
//             style={{
//               maxWidth: "100%",
//               maxHeight: "300px",
//               display: "block",
//               margin: "0 auto",
//             }}
//           />
//         </div>
//       )}

//       {/* Prediction Result */}
//       {prediction && (
//         <div style={{ marginTop: "25px", textAlign: "center" }}>
//           <h3>Analysis Result:</h3>
//           <div style={getPredictionStyle()}>
//             {prediction.label}: {prediction.confidence.toFixed(2)}%
//           </div>
//           <p style={{ marginTop: "5px", color: "#666" }}>
//             Predicted Index: {prediction.predicted_index}
//           </p>
//         </div>
//       )}
//     </div>
//   );
// };

// export default Uploader;

import React, { useState } from "react";
import axios from "axios";
import "./Upload.css";

const API_URL = "http://127.0.0.1:8000/predict";

const Upload = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    setSelectedFile(file);
    setPrediction(null);
    setError(null);
    setPreviewUrl(file ? URL.createObjectURL(file) : "");
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError("Please select an image file first.");
      return;
    }
    setLoading(true);
    setError(null);
    setPrediction(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await axios.post(API_URL, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setPrediction(response.data);
    } catch (err) {
      console.error(
        "Upload Error:",
        err.response ? err.response.data : err.message
      );
      setError("Failed to get prediction. Check console for details.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="upload-container">
      <h2>Upload Image for Mask Detection</h2>
      <input
        type="file"
        accept="image/jpeg, image/png"
        onChange={handleFileChange}
      />
      <button onClick={handleUpload} disabled={!selectedFile || loading}>
        {loading ? "Processing..." : "Analyze"}
      </button>

      {error && <p className="error">{error}</p>}

      {previewUrl && (
        <div className="preview-box">
          <h3>Preview</h3>
          <img src={previewUrl} alt="Preview" />
        </div>
      )}

      {prediction && (
        <div
          className="result-box"
          style={{ backgroundColor: prediction.color }}
        >
          <p>
            {prediction.label}: {prediction.confidence.toFixed(2)}%
          </p>
          <small>Predicted Index: {prediction.predicted_index}</small>
        </div>
      )}
    </div>
  );
};

export default Upload;
