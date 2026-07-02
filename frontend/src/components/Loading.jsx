import "./Loading.css";

export default function Loading() {
  return (
    <div className="loading-container">
      <div className="loading-content">
        <div className="loading-spinner">
          <div className="spinner-ring"></div>
          <div className="spinner-ring"></div>
          <div className="spinner-ring"></div>
        </div>
        <div className="loading-text">
          <h2>Analyzing Your Resume</h2>
          <div className="loading-steps">
            <div className="step">
              <span className="step-icon">📄</span>
              <span className="step-text">Parsing Resume</span>
              <span className="step-dot">•</span>
            </div>
            <div className="step">
              <span className="step-icon">🔍</span>
              <span className="step-text">Extracting Skills</span>
              <span className="step-dot">•</span>
            </div>
            <div className="step">
              <span className="step-icon">📊</span>
              <span className="step-text">Analyzing Match</span>
              <span className="step-dot">•</span>
            </div>
            <div className="step">
              <span className="step-icon">📝</span>
              <span className="step-text">Generating Report</span>
            </div>
          </div>
          <p className="loading-tip">This may take a moment...</p>
        </div>
      </div>
    </div>
  );
}