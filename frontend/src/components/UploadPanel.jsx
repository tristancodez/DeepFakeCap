import { useMemo } from "react";

function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

export default function UploadPanel({
  file,
  moduleName,
  loading,
  result,
  error,
  onFileChange,
  onModuleChange,
  onSubmit
}) {
  const label = useMemo(() => {
    if (!file) return "Select video (.mp4/.avi/.mov)";
    return file.name;
  }, [file]);

  return (
    <section className="card upload-card">
      <h2>Detection Module</h2>
      <p className="muted">Choose model, upload one video, and get an instant deepfake score.</p>

      <label className="module-picker">
        <span>Prediction Module</span>
        <select value={moduleName} onChange={(event) => onModuleChange(event.target.value)}>
          <option value="fusion">Fusion (Adaptive Gates)</option>
          <option value="spatial">Spatial</option>
          <option value="rppg">rPPG (Physiology)</option>
          <option value="temporal">Temporal (Motion)</option>
        </select>
      </label>

      <label className="file-input">
        <input type="file" accept="video/*" onChange={onFileChange} />
        <span>{label}</span>
      </label>

      <button onClick={onSubmit} disabled={!file || loading}>
        {loading ? "Analyzing..." : "Run Detection"}
      </button>

      {error && <p className="error">{error}</p>}

      {result && (
        <>
          {moduleName === "fusion" ? (
            <>
              <div className="fusion-summary">
                <div>
                  <p className="metric-label">Final Fake Probability</p>
                  <p className="metric-value">{formatPercent(result.final_score)}</p>
                </div>
                <div>
                  <p className="metric-label">Final Confidence</p>
                  <p className="metric-value">{formatPercent(result.final_confidence)}</p>
                </div>
                <div>
                  <p className="metric-label">Decision</p>
                  <p className="metric-value decision">{String(result.decision).toUpperCase()}</p>
                </div>
              </div>

              <div className="fusion-panel">
                <h3>Adaptive Module Weights</h3>
                {Object.entries(result.modules).map(([name, details]) => (
                  <div key={name} className="weight-row">
                    <div className="weight-head">
                      <span>{name.toUpperCase()}</span>
                      <span>{formatPercent(details.weight)}</span>
                    </div>
                    <div className="weight-bar">
                      <span style={{ width: `${Math.max(2, details.weight * 100)}%` }} />
                    </div>
                    <p className="weight-meta">
                      score {formatPercent(details.score)} | gate {formatPercent(details.gate)} | reliability {formatPercent(details.reliability)}
                    </p>
                  </div>
                ))}
              </div>

              <div className="result-grid quality-grid">
                <div>
                  <p className="metric-label">Video Blur Quality</p>
                  <p className="metric-value">{formatPercent(result.quality.blur_quality)}</p>
                </div>
                <div>
                  <p className="metric-label">Lighting Quality</p>
                  <p className="metric-value">{formatPercent(result.quality.lighting_quality)}</p>
                </div>
                <div>
                  <p className="metric-label">Noise Quality</p>
                  <p className="metric-value">{formatPercent(result.quality.noise_quality)}</p>
                </div>
                <div>
                  <p className="metric-label">Motion Quality</p>
                  <p className="metric-value">{formatPercent(result.quality.motion_quality)}</p>
                </div>
                <div>
                  <p className="metric-label">Overall Video Quality</p>
                  <p className="metric-value">{formatPercent(result.quality.overall_quality)}</p>
                </div>
              </div>
            </>
          ) : (
            <div className="result-grid">
              {moduleName === "spatial" ? (
                <>
                  <div>
                    <p className="metric-label">Fake Probability</p>
                    <p className="metric-value">{formatPercent(result.spatial_score)}</p>
                  </div>
                  <div>
                    <p className="metric-label">Std. Confidence</p>
                    <p className="metric-value">{result.spatial_confidence.toFixed(4)}</p>
                  </div>
                </>
              ) : moduleName === "rppg" ? (
                <>
                  <div>
                    <p className="metric-label">Fake Probability</p>
                    <p className="metric-value">{formatPercent(result.rppg_score)}</p>
                  </div>
                  <div>
                    <p className="metric-label">rPPG Confidence</p>
                    <p className="metric-value">{formatPercent(result.rppg_confidence)}</p>
                  </div>
                  <div>
                    <p className="metric-label">Estimated HR</p>
                    <p className="metric-value">{result.estimated_hr_bpm.toFixed(1)} bpm</p>
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <p className="metric-label">Fake Probability</p>
                    <p className="metric-value">{formatPercent(result.temporal_score)}</p>
                  </div>
                  <div>
                    <p className="metric-label">Temporal Confidence</p>
                    <p className="metric-value">{formatPercent(result.temporal_confidence)}</p>
                  </div>
                  <div>
                    <p className="metric-label">Warp Error</p>
                    <p className="metric-value">{result.warp_error.toFixed(4)}</p>
                  </div>
                  <div>
                    <p className="metric-label">Flicker Index</p>
                    <p className="metric-value">{result.flicker_index.toFixed(4)}</p>
                  </div>
                </>
              )}
              <div>
                <p className="metric-label">Frames Used</p>
                <p className="metric-value">{result.num_frames}</p>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
