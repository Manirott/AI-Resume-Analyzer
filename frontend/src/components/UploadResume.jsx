import { useState } from "react";
import api from "../services/api";
import "./UploadResume.css";

export default function UploadResume({ setResumeData }) {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);

  const uploadResume = async () => {
    if (!file) {
      alert("Please select a PDF.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      setUploading(true);
      setUploadProgress(0);

      // Simulate progress for better UX
      const progressInterval = setInterval(() => {
        setUploadProgress((prev) => {
          if (prev >= 90) {
            clearInterval(progressInterval);
            return 90;
          }
          return prev + 10;
        });
      }, 300);

      const response = await api.post("/upload-resume", formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
        onUploadProgress: (progressEvent) => {
          const progress = Math.round(
            (progressEvent.loaded * 100) / progressEvent.total
          );
          setUploadProgress(progress);
        },
      });

      clearInterval(progressInterval);
      setUploadProgress(100);

      setResumeData(response.data.analysis);
      alert("✅ Resume uploaded successfully!");

    } catch (err) {
      console.error(err);
      alert("❌ Upload failed. Please try again.");
    } finally {
      setTimeout(() => {
        setUploading(false);
        setUploadProgress(0);
        setFile(null);
      }, 500);
    }
  };

  return (
    <div className="upload-container">
      <div className="upload-header">
        <h2>📄 Upload Resume</h2>
        <p className="upload-subtitle">Supported format: PDF</p>
      </div>

      <div className="upload-area">
        <input
          type="file"
          accept=".pdf"
          id="file-input"
          onChange={(e) => setFile(e.target.files[0])}
          disabled={uploading}
        />
        <label htmlFor="file-input" className={`file-label ${file ? "has-file" : ""}`}>
          {file ? (
            <>
              <span className="file-icon">📎</span>
              <span className="file-name">{file.name}</span>
              <span className="file-size">
                {(file.size / 1024).toFixed(1)} KB
              </span>
            </>
          ) : (
            <>
              <span className="upload-icon">📤</span>
              <span className="upload-text">Click to upload or drag & drop</span>
              <span className="upload-hint">PDF files only</span>
            </>
          )}
        </label>

        {uploading && (
          <div className="upload-progress">
            <div className="progress-bar">
              <div
                className="progress-fill"
                style={{ width: `${uploadProgress}%` }}
              ></div>
            </div>
            <span className="progress-text">{uploadProgress}%</span>
          </div>
        )}

        <button
          className={`upload-btn ${!file || uploading ? "disabled" : ""}`}
          onClick={uploadResume}
          disabled={!file || uploading}
        >
          {uploading ? (
            <>
              <span className="spinner-small"></span>
              Uploading...
            </>
          ) : (
            "Upload Resume"
          )}
        </button>
      </div>
    </div>
  );
}