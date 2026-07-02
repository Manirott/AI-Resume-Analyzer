import { useState } from "react";
import api from "../services/api";
import "./JobDescription.css";

export default function JobDescription({
  resumeData,
  setAtsResult,
  setLoading,
}) {
  const [jobDescription, setJobDescription] = useState("");
  const [analyzing, setAnalyzing] = useState(false);

  const analyzeResume = async () => {
    if (!resumeData) {
      alert("📄 Please upload your resume first.");
      return;
    }

    if (!jobDescription.trim()) {
      alert("📋 Please paste a job description.");
      return;
    }

    const payload = {
      resume: resumeData,
      job_description: jobDescription,
    };

    try {
      setAnalyzing(true);
      setLoading(true);

      const response = await api.post("/ats-score", payload);

      // Handle different response formats
      const result = response.data.ats_result || response.data;
      setAtsResult(result);

    } catch (err) {
      console.error(err);
      alert("❌ Analysis failed. Please try again.");
    } finally {
      setAnalyzing(false);
      setLoading(false);
    }
  };

  return (
    <div className="jd-container">
      <div className="jd-header">
        <h2>💼 Job Description</h2>
        {resumeData ? (
          <span className="resume-status success">
            ✅ Resume loaded: {resumeData.name || "Uploaded"}
          </span>
        ) : (
          <span className="resume-status warning">
            ⚠️ Upload resume first
          </span>
        )}
      </div>

      <div className="jd-textarea-wrapper">
        <textarea
          className="jd-textarea"
          rows={10}
          value={jobDescription}
          onChange={(e) => setJobDescription(e.target.value)}
          placeholder={`Paste the job description here...

Example:
We are looking for a Python Developer with experience in FastAPI, Docker, and AWS.`}
          disabled={analyzing}
        />
        <div className="jd-character-count">
          {jobDescription.length} characters
        </div>
      </div>

      <button
        className={`analyze-btn ${analyzing || !resumeData ? "disabled" : ""}`}
        onClick={analyzeResume}
        disabled={analyzing || !resumeData}
      >
        {analyzing ? (
          <>
            <span className="spinner-small"></span>
            Analyzing...
          </>
        ) : (
          "🚀 Analyze Resume"
        )}
      </button>
    </div>
  );
}