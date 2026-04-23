import { useState } from "react";
import UploadPanel from "./components/UploadPanel";
import { predictFusion, predictRppg, predictSpatial, predictTemporal } from "./api/client";

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedModule, setSelectedModule] = useState("spatial");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const onFileChange = (event) => {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    setResult(null);
    setError("");
  };

  const onSubmit = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError("");

    try {
      let data;
      if (selectedModule === "rppg") {
        data = await predictRppg(selectedFile);
      } else if (selectedModule === "temporal") {
        data = await predictTemporal(selectedFile);
      } else if (selectedModule === "fusion") {
        data = await predictFusion(selectedFile);
      } else {
        data = await predictSpatial(selectedFile);
      }
      setResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="layout">
      <header>
        <p className="tag">Capstone Demo</p>
        <h1>Deepfake Detection Console</h1>
      </header>

      <UploadPanel
        file={selectedFile}
        moduleName={selectedModule}
        loading={loading}
        result={result}
        error={error}
        onFileChange={onFileChange}
        onModuleChange={setSelectedModule}
        onSubmit={onSubmit}
      />
    </main>
  );
}
