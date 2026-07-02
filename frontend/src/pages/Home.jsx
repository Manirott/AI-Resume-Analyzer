import { useState } from "react";
import Navbar from "../components/Navbar";
import UploadResume from "../components/UploadResume";
import JobDescription from "../components/JobDescription";
import ATSResult from "../components/ATSResult";
import "./Home.css";

export default function Home() {
  const [resumeData, setResumeData] = useState(null);
  const [atsResult, setAtsResult] = useState(null);
  const [loading, setLoading] = useState(false);

  return (
    <div className="home-container">
      <Navbar />

      <div className="main-content">
        <div className="content-wrapper">
          <UploadResume setResumeData={setResumeData} />

          <JobDescription
            resumeData={resumeData}
            setAtsResult={setAtsResult}
            setLoading={setLoading}
          />

          <ATSResult
            atsResult={atsResult}
            loading={loading}
          />
        </div>
      </div>
    </div>
  );
}