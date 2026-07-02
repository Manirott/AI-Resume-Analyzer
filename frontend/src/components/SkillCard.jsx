import "./SkillCard.css";

export default function SkillCard({ skill, matched, similarity }) {
  const displaySkill = typeof skill === 'object' ? skill.job_skill || skill.skill || skill.name : skill;

  return (
    <span className={`skill-card ${matched ? "matched" : "missing"}`}>
      <span className="skill-name">{displaySkill}</span>
      {similarity && (
        <span className="skill-similarity">{similarity}%</span>
      )}
    </span>
  );
}