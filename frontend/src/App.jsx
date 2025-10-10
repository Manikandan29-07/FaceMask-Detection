import { useState } from "react";
import reactLogo from "./assets/react.svg";
import viteLogo from "/vite.svg";
import "./App.css";
import Uploader from "./components/upload";
import WebcamClassifier from "./components/webcam";

function App() {
  return (
    <>
      <Uploader />
      {/* <WebcamClassifier /> */}
    </>
  );
}

export default App;
