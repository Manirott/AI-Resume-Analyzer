import SkillCard from "./SkillCard";
import Loading from "./Loading";
import "./ATSResult.css"; // We'll create this

export default function ATSResult({ atsResult, loading }) {
  if (loading) return <Loading />;

  if (!atsResult) return null;

  const score = atsResult.score || atsResult.ats_score || 0;
  const matchedSkills = atsResult.matched_skills || [];
  const missingSkills = atsResult.missing_skills || [];
  const recommendation = atsResult.recommendation || "";

  // Determine score color
  const getScoreColor = (score) => {
    if (score >= 80) return "#22c55e";
    if (score >= 60) return "#f59e0b";
    if (score >= 40) return "#f97316";
    return "#ef4444";
  };

  const getScoreLabel = (score) => {
    if (score >= 80) return "Excellent Match! 🎉";
    if (score >= 60) return "Good Match! 📈";
    if (score >= 40) return "Moderate Match 📊";
    return "Needs Improvement 🔄";
  };

  return (
    <div className="ats-result-container">
      {/* Score Card */}
      <div className="score-card">
        <div className="score-header">
          <h2>📊 ATS Compatibility Score</h2>
        </div>
        <div className="score-display">
          <div className="score-circle">
            <svg viewBox="0 0 120 120" className="score-ring">
              <circle
                cx="60"
                cy="60"
                r="54"
                fill="none"
                stroke="#e5e7eb"
                strokeWidth="8"
              />
              <circle
                cx="60"
                cy="60"
                r="54"
                fill="none"
                stroke={getScoreColor(score)}
                strokeWidth="8"
                strokeDasharray={`${score * 3.39} 339`}
                strokeDashoffset="0"
                className="score-ring-progress"
              />
            </svg>
            <div className="score-text">
              <span className="score-value">{Math.round(score)}%</span>
              <span className="score-label">{getScoreLabel(score)}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Skills Section */}
      <div className="skills-section">
        <div className="skills-grid">
          {/* Matched Skills */}
          <div className="skill-category">
            <div className="category-header">
              <h3>✅ Matched Skills</h3>
              <span className="badge success">{matchedSkills.length}</span>
            </div>
            <div className="skill-list">
              {matchedSkills.length === 0 ? (
                <p className="empty-message">No skills matched yet</p>
              ) : (
                matchedSkills.map((skill, index) => (
                  <SkillCard
                    key={index}
                    skill={skill.job_skill || skill}
                    matched={true}
                    similarity={skill.similarity}
                  />
                ))
              )}
            </div>
          </div>

          {/* Missing Skills */}
          <div className="skill-category">
            <div className="category-header">
              <h3>❌ Missing Skills</h3>
              <span className="badge danger">{missingSkills.length}</span>
            </div>
            <div className="skill-list">
              {missingSkills.length === 0 ? (
                <p className="empty-message success-text">All skills matched! 🎉</p>
              ) : (
                missingSkills.map((skill, index) => (
                  <SkillCard key={index} skill={skill} matched={false} />
                ))
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Recommendations */}
      {recommendation && (
        <div className="recommendation-section">
          <h3>💡 Recommendations</h3>
          <div className="recommendation-content">
            {recommendation.split("\n").map((line, index) => {
              // Format numbered recommendations
              const match = line.match(/^(\d+\.)\s*(.*)/);
              if (match) {
                return (
                  <div key={index} className="recommendation-item">
                    <span className="recommendation-number">{match[1]}</span>
                    <span className="recommendation-text">{match[2]}</span>
                  </div>
                );
              }
              if (line.trim()) {
                return (
                  <p key={index} className="recommendation-text">
                    {line}
                  </p>
                );
              }
              return null;
            })}
          </div>
        </div>
      )}
    </div>
  );
}