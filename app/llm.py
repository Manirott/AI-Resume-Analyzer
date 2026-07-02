"""
app/llm.py

Production-level LLM utilities for the AI Resume Analyzer, running fully
locally against Ollama (qwen2.5:1.5b).

Why false positives happen with a small local model, and what this fixes:

1. qwen2.5:1.5b is a 1.5B model — it WILL occasionally return malformed or
   loosely-structured JSON. `call_ollama()` uses Ollama's `format: "json"`
   grammar-constrained decoding, low temperature, retries, and a regex
   fallback extractor so a bad generation doesn't crash the pipeline.
2. Skill matching does NOT use substring containment ("java" in "javascript"
   used to false-positive). It normalizes skills, resolves aliases, and
   only does exact/word-boundary comparisons for the fast path.
3. For skills the alias table doesn't know about (e.g. "Postgres" vs
   "PostgreSQL", or paraphrased skills), it falls back to EMBEDDING
   similarity via a local Hugging Face Sentence Transformer
   (BAAI/bge-small-en-v1.5), gated by EMBEDDING_THRESHOLD — this is
   semantic, not lexical, so it catches real variants without the
   "contains" bug.
4. Embeddings are cached in-memory (EMBEDDING_CACHE) since the same skill
   names recur across many resumes/job descriptions — avoids recomputing
   the same embedding twice.

Install deps:
    pip install requests pydantic sentence-transformers

Requires Ollama running locally (for text generation only) with:
    ollama pull qwen2.5:1.5b

The embedding model (BAAI/bge-small-en-v1.5) is downloaded automatically
by sentence-transformers on first run and loaded once at import time.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import List, Optional

import numpy as np
import requests
from pydantic import BaseModel, Field, ValidationError, field_validator
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("resume_analyzer.llm")
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"
EMBEDDING_THRESHOLD = 0.90
EMBEDDING_CACHE: dict[str, np.ndarray] = {}

REQUEST_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))  # local CPU can be slow

# Loaded once at import time (application startup), not per-request.
embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")


# --------------------------------------------------------------------------
# Skill normalization (fast path — no LLM/embedding calls)
# --------------------------------------------------------------------------
def _clean_text(raw: str) -> str:
    """Lowercase; keep letters/digits/+/#/.; convert hyphens to spaces;
    strip other punctuation (parentheses, commas, etc.) as whitespace;
    collapse whitespace runs.

    Used for BOTH the skill token and the text being searched, so
    punctuation differences between how a skill is phrased and how the
    resume/job text phrases it don't cause a silent mismatch. Critically,
    hyphens become spaces rather than being deleted — deleting them merges
    hyphenated multi-word terms into an unmatchable string, e.g.
    "Retrieval-Augmented Generation (RAG)" must become
    "retrieval augmented generation rag", NOT "retrievalaugmented ...".
    """
    cleaned = raw.lower().replace("-", " ")
    cleaned = re.sub(r"[^a-z0-9+#. ]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


SKILL_ALIASES = {
    "javascript": ["js", "javascript", "vanilla js", "es6", "ecmascript"],
    "typescript": ["ts", "typescript"],
    "react": ["react", "react.js", "reactjs"],
    "node.js": ["node", "node.js", "nodejs"],
    "java": ["java"],  # deliberately NOT matched by "javascript"
    "python": ["python", "python3", "py"],
    "fastapi": ["fastapi", "fast api"],
    "django": ["django"],
    "flask": ["flask"],
    "mysql": ["mysql"],
    "postgresql": ["postgres", "postgresql"],
    "sqlite": ["sqlite"],
    "mssql": ["mssql", "t-sql", "sql server", "microsoft sql server"],
    "sql": ["sql"],  # only the generic term stays generic
    "aws": ["aws", "amazon web services"],
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab", "version control"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c sharp"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "rest api": ["rest api", "restful api", "rest", "restful"],
    "graphql": ["graphql"],
}

# Alias keys are cleaned through the same pipeline as lookups, so entries
# with hyphens (e.g. "t-sql") still resolve correctly after normalization.
_ALIAS_TO_CANONICAL = {
    _clean_text(alias): canonical
    for canonical, aliases in SKILL_ALIASES.items()
    for alias in aliases
}


def normalize_skill(raw: str) -> str:
    """Clean + resolve via alias table. No substring matching — exact
    lookup only. Unknown skills are returned cleaned but unmodified, to be
    handled by embedding similarity later if needed.
    """
    cleaned = _clean_text(raw)
    return _ALIAS_TO_CANONICAL.get(cleaned, cleaned)


def skill_present_in_text(skill: str, text: str) -> bool:
    """Word-boundary match against a normalized version of `text` — 'java'
    will never match inside 'javascript'. `text` is run through the same
    cleaning pipeline as `skill` so punctuation differences (hyphens,
    parentheses) don't cause a false negative, e.g. a skill phrase like
    "retrieval augmented generation rag" (normalized from
    "Retrieval-Augmented Generation (RAG)") correctly matches resume text
    phrased as "Retrieval-Augmented Generation (RAG)" even though the raw
    punctuation differs.

    Also tolerant of simple singular/plural mismatches (e.g. "Embeddings"
    required vs. "Embedding" written singular in a resume bullet).
    """
    normalized_text = _clean_text(text)

    variants = {skill}
    if skill.endswith("s") and not skill.endswith("ss"):
        variants.add(skill[:-1])
    else:
        variants.add(skill + "s")

    for variant in variants:
        pattern = r"(?<![a-zA-Z0-9+#.])" + re.escape(variant) + r"(?![a-zA-Z0-9+#.])"
        if re.search(pattern, normalized_text):
            return True
    return False


# --------------------------------------------------------------------------
# Embeddings (semantic fallback for skills the alias table doesn't cover)
# --------------------------------------------------------------------------
def get_embedding(text: str) -> Optional[np.ndarray]:
    key = text.strip().lower()
    if key in EMBEDDING_CACHE:
        return EMBEDDING_CACHE[key]

    try:
        embedding = embedding_model.encode(
            [key],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        EMBEDDING_CACHE[key] = embedding
        return embedding
    except Exception as e:
        logger.warning(f"Embedding computation failed for '{text}': {e}")
        return None


def get_embeddings_batch(texts: List[str]) -> dict:
    """Compute embeddings for many texts in ONE encode() call instead of one
    call per string. Cache hits are skipped; only uncached texts are sent to
    the model, and results are written back to EMBEDDING_CACHE.
    """
    keys = [t.strip().lower() for t in texts]
    uncached = [k for k in dict.fromkeys(keys) if k not in EMBEDDING_CACHE]

    if uncached:
        try:
            vectors = embedding_model.encode(
                uncached,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            for k, v in zip(uncached, vectors):
                EMBEDDING_CACHE[k] = v
        except Exception as e:
            logger.warning(f"Batch embedding computation failed: {e}")

    return {k: EMBEDDING_CACHE.get(k) for k in keys}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # Embeddings are already normalized (normalize_embeddings=True), so
    # cosine similarity reduces to a plain dot product.
    return float(np.dot(a, b))


# Small embedding models routinely score lexically/conceptually related but
# functionally distinct tech terms above a 0.90 cosine threshold (e.g.
# "TypeScript" vs "JavaScript" — different languages, similar name and
# domain). A hard blocklist is the reliable fix; the threshold alone can't
# separate "similar wording" from "same skill" for pairs like this. Extend
# this set whenever a new false positive like this is spotted.
SEMANTIC_MATCH_BLOCKLIST = {
    frozenset({"typescript", "javascript"}),
    frozenset({"java", "javascript"}),
    frozenset({"mysql", "postgresql"}),
    frozenset({"mysql", "mssql"}),
    frozenset({"mysql", "sqlite"}),
    frozenset({"postgresql", "sqlite"}),
    frozenset({"postgresql", "mssql"}),
    frozenset({"sqlite", "mssql"}),
    frozenset({"react", "react native"}),
    frozenset({"deep learning", "machine learning"}),
}


def semantic_match_batch(
    job_skills: List[str], resume_skills: List[str]
) -> dict:
    """Match every unmatched job skill against every unmatched resume skill
    using a single similarity matrix computed from two batched encode()
    calls, instead of N*M individual embedding requests.

    Returns {job_skill: (resume_skill, score)} for pairs above threshold,
    each resume skill used at most once (best score wins). Pairs in
    SEMANTIC_MATCH_BLOCKLIST are rejected even if their embedding
    similarity clears the threshold.
    """
    if not job_skills or not resume_skills:
        return {}

    job_emb_map = get_embeddings_batch(job_skills)
    resume_emb_map = get_embeddings_batch(resume_skills)

    valid_job = [s for s in job_skills if job_emb_map.get(s.strip().lower()) is not None]
    valid_resume = [s for s in resume_skills if resume_emb_map.get(s.strip().lower()) is not None]
    if not valid_job or not valid_resume:
        return {}

    job_matrix = np.stack([job_emb_map[s.strip().lower()] for s in valid_job])
    resume_matrix = np.stack([resume_emb_map[s.strip().lower()] for s in valid_resume])

    # (n_job, n_resume) similarity matrix — one matrix multiply instead of
    # n_job * n_resume separate dot products.
    similarity = job_matrix @ resume_matrix.T

    used_resume_idx = set()
    results = {}
    # Greedily assign highest-scoring pairs first so one resume skill
    # doesn't get silently reused across multiple job skills.
    pairs = [
        (similarity[i, j], i, j)
        for i in range(len(valid_job))
        for j in range(len(valid_resume))
    ]
    pairs.sort(key=lambda p: p[0], reverse=True)

    matched_job_idx = set()
    for score, i, j in pairs:
        if score < EMBEDDING_THRESHOLD:
            break
        if i in matched_job_idx or j in used_resume_idx:
            continue
        job_skill, resume_skill = valid_job[i], valid_resume[j]
        if frozenset({job_skill, resume_skill}) in SEMANTIC_MATCH_BLOCKLIST:
            logger.info(
                f"Semantic match blocked (known-confusable pair): "
                f"'{job_skill}' vs '{resume_skill}' (score={score:.3f})"
            )
            continue
        logger.info(
            f"Semantic match accepted: '{job_skill}' <- '{resume_skill}' (score={score:.3f})"
        )
        results[job_skill] = (resume_skill, float(score))
        matched_job_idx.add(i)
        used_resume_idx.add(j)

    return results


# --------------------------------------------------------------------------
# Structured schemas
# --------------------------------------------------------------------------
def _coerce_str(v):
    """Small local models don't always respect 'string' in the schema —
    they may emit null for an unknown field, or a nested object instead of
    plain text. Normalize instead of letting one bad field fail the whole
    resume/job parse.
    """
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        # Common shape drift: {"name": "...", "description": "...", ...}
        # instead of a plain string. Flatten it into readable text rather
        # than discarding the data.
        parts = []
        for key in ("name", "title", "description", "details", "duration"):
            val = v.get(key)
            if val:
                parts.append(str(val))
        tech = v.get("technologies") or v.get("tech_stack") or v.get("stack")
        if tech:
            parts.append(f"Tech: {tech if isinstance(tech, str) else ', '.join(tech)}")
        return " - ".join(parts) if parts else json.dumps(v)
    if isinstance(v, list):
        return ", ".join(_coerce_str(item) for item in v)
    return str(v)


def _coerce_str_list(v):
    if v is None:
        return []
    if not isinstance(v, list):
        v = [v]
    return [_coerce_str(item) for item in v]


def _coerce_optional_float(v):
    if v is None or isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        match = re.search(r"\d+(\.\d+)?", v)
        return float(match.group()) if match else None
    return None


class ExperienceItem(BaseModel):
    title: str = ""
    company: str = ""
    duration: str = ""
    description: str = ""

    @field_validator("title", "company", "duration", "description", mode="before")
    @classmethod
    def _coerce_fields(cls, v):
        return _coerce_str(v)


class ResumeAnalysis(BaseModel):
    name: str = ""
    summary: str = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[ExperienceItem] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    total_experience_years: Optional[float] = None

    @field_validator("name", "summary", mode="before")
    @classmethod
    def _coerce_text_fields(cls, v):
        return _coerce_str(v)

    @field_validator("skills", "education", "projects", "certifications", mode="before")
    @classmethod
    def _coerce_list_fields(cls, v):
        return _coerce_str_list(v)

    @field_validator("total_experience_years", mode="before")
    @classmethod
    def _coerce_years(cls, v):
        return _coerce_optional_float(v)


class JobRequirements(BaseModel):
    required_skills: List[str] = Field(default_factory=list)
    nice_to_have_skills: List[str] = Field(default_factory=list)
    min_experience_years: Optional[float] = None
    role_title: str = ""

    @field_validator("required_skills", "nice_to_have_skills", mode="before")
    @classmethod
    def _coerce_list_fields(cls, v):
        return _coerce_str_list(v)

    @field_validator("min_experience_years", mode="before")
    @classmethod
    def _coerce_years(cls, v):
        return _coerce_optional_float(v)

    @field_validator("role_title", mode="before")
    @classmethod
    def _coerce_role_title(cls, v):
        return _coerce_str(v)


# --------------------------------------------------------------------------
# Ollama call wrapper — robust to small-model JSON flakiness
# --------------------------------------------------------------------------
def _extract_json_block(text: str) -> Optional[dict]:
    """Small models sometimes wrap JSON in prose or code fences despite
    instructions. Try direct parse first, then regex-extract the first
    {...} block as a fallback.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def call_ollama(system_prompt: str, user_prompt: str, retries: int = 2) -> dict:
    """Call local Ollama /api/generate in JSON mode with retries."""
    full_prompt = (
        f"### System:\n{system_prompt}\n\n"
        f"### User:\n{user_prompt}\n\n"
        f"### JSON Response:\n"
    )

    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "prompt": full_prompt,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            raw_text = resp.json().get("response", "")
            parsed = _extract_json_block(raw_text)
            if parsed is not None:
                return parsed
            last_error = f"Could not parse JSON from response: {raw_text[:200]}"
        except Exception as e:
            last_error = str(e)

        logger.warning(f"Ollama call attempt {attempt + 1} failed: {last_error}")

    logger.error(f"Ollama call failed after {retries + 1} attempts: {last_error}")
    return {}


# --------------------------------------------------------------------------
# Resume analysis
# --------------------------------------------------------------------------
def analyze_resume(text: str) -> dict:
    """Extract structured resume data. Skills are constrained to what is
    EXPLICITLY present in the text — do not let the model infer skills
    from job titles or context, which is the biggest source of false
    positive skill matches.
    """
    system_prompt = (
        "You are a precise resume parser. Extract ONLY information explicitly "
        "stated in the resume text. Do NOT infer skills from job titles or "
        "general context. Never infer a framework or tool from a programming "
        "language or platform alone — for example: Python does not imply "
        "Django or Flask; JavaScript does not imply React or Vue; AWS does "
        "not imply EC2 or Lambda; Docker does not imply Kubernetes. Only "
        "list a skill if it is named explicitly in the text. List skills "
        "exactly as named in the resume text. Extract 'projects' as short "
        "descriptions of each project explicitly listed, and "
        "'certifications' as the exact certification names listed. "
        "Respond with ONLY a valid JSON object, no markdown, no explanation, "
        "matching exactly this schema:\n"
        '{"name": "", "summary": "", "skills": [], '
        '"experience": [{"title": "", "company": "", "duration": "", "description": ""}], '
        '"education": [], "projects": [], "certifications": [], '
        '"total_experience_years": null}'
    )

    # Keep the prompt short — a 1.5B model degrades fast on long contexts.
    data = call_ollama(system_prompt, text[:6000])

    try:
        parsed = ResumeAnalysis(**data)
    except ValidationError as e:
        logger.error(f"Resume analysis validation failed, using empty structure: {e}")
        parsed = ResumeAnalysis()

    result = parsed.model_dump()
    result["normalized_skills"] = sorted(
        {normalize_skill(s) for s in parsed.skills if s.strip()}
    )
    # Keep the raw text alongside the parsed structure. A small local model
    # will sometimes under-extract skills (especially from resumes with
    # messy PDF-extraction artifacts, e.g. category labels detached from
    # their values). ats_score() uses this as a deterministic keyword-scan
    # safety net so a missed extraction doesn't silently become a missed
    # skill match.
    result["raw_text"] = text
    return result


def extract_job_requirements(job_description: str) -> JobRequirements:
    system_prompt = (
        "You are a precise job description parser. Separate skills into "
        "'required_skills' (explicitly required/must-have) and "
        "'nice_to_have_skills' (preferred/bonus). Do not infer skills that "
        "aren't explicitly named. Never infer a framework or tool from a "
        "programming language or platform alone (e.g. Python does not imply "
        "Django; AWS does not imply EC2). Respond with ONLY a valid JSON "
        "object, no markdown, matching exactly this schema:\n"
        '{"required_skills": [], "nice_to_have_skills": [], '
        '"min_experience_years": null, "role_title": ""}'
    )
    data = call_ollama(system_prompt, job_description[:4000])
    try:
        return JobRequirements(**data)
    except ValidationError as e:
        logger.error(f"Job requirement extraction validation failed: {e}")
        return JobRequirements()


# --------------------------------------------------------------------------
# ATS scoring
# --------------------------------------------------------------------------
def _match_skills(resume_skills: List[str], job_skills: List[str]) -> dict:
    """Two-tier matching:
      1. Fast exact/alias match on normalized skill names.
      2. For unmatched job skills, semantic embedding match against
         unmatched resume skills, gated by EMBEDDING_THRESHOLD, computed
         via a single batched similarity matrix (see semantic_match_batch).
    """
    resume_norm = {normalize_skill(s): s for s in resume_skills if s.strip()}
    job_norm = {normalize_skill(s): s for s in job_skills if s.strip()}

    matched, missing = [], []
    matched_resume_canonicals = set()
    unmatched_job_canonicals = []

    for canonical, original in job_norm.items():
        if canonical in resume_norm:
            matched.append(original)
            matched_resume_canonicals.add(canonical)
        else:
            unmatched_job_canonicals.append(canonical)

    remaining_resume_canonicals = [
        c for c in resume_norm if c not in matched_resume_canonicals
    ]

    if unmatched_job_canonicals and remaining_resume_canonicals:
        # semantic_match_batch works on canonical strings directly, so its
        # returned resume-side key is guaranteed to be one of
        # remaining_resume_canonicals — no ambiguity between e.g.
        # "postgres" and "postgresql" like a plain list.remove() would have.
        semantic_results = semantic_match_batch(
            unmatched_job_canonicals, remaining_resume_canonicals
        )
        for canonical in unmatched_job_canonicals:
            if canonical in semantic_results:
                matched.append(job_norm[canonical])
            else:
                missing.append(job_norm[canonical])
    else:
        missing.extend(job_norm[c] for c in unmatched_job_canonicals)

    return {
        "matched": matched,
        "missing": missing,
        "match_ratio": len(matched) / len(job_norm) if job_norm else 1.0,
    }


def _skill_coverage_in_text(skills: List[str], text: str) -> float:
    """Fraction of `skills` found via word-boundary match inside `text`."""
    if not skills:
        return 1.0
    text_lower = text.lower()
    hits = sum(1 for s in skills if skill_present_in_text(normalize_skill(s), text_lower))
    return hits / len(skills)


def _score_projects(resume: dict, job_req: JobRequirements) -> float:
    """Reward projects that demonstrably use the job's required skills.
    No required skills to check against -> neutral score. Required skills
    exist but no projects listed -> partial credit only (not a hard zero,
    since some strong candidates simply don't list projects separately).
    """
    projects_text = " ".join(resume.get("projects") or [])
    if not job_req.required_skills:
        return 1.0
    if not projects_text.strip():
        return 0.3
    return _skill_coverage_in_text(job_req.required_skills, projects_text)


def _score_education_certifications(resume: dict, job_req: JobRequirements) -> float:
    """Certifications that explicitly match required/nice-to-have skills
    score highest. Plain presence of education/certifications with no
    direct skill match still earns partial credit over having neither.
    """
    certifications = resume.get("certifications") or []
    education = resume.get("education") or []
    relevant_skills = job_req.required_skills + job_req.nice_to_have_skills

    if not relevant_skills:
        return 1.0

    cert_text = " ".join(certifications)
    if cert_text.strip():
        cert_coverage = _skill_coverage_in_text(relevant_skills, cert_text)
        if cert_coverage > 0:
            return 0.5 + 0.5 * cert_coverage
        return 0.4 if education else 0.2
    return 0.4 if education else 0.2


def _keyword_scan_skills(raw_text: str, extra_candidates: List[str]) -> List[str]:
    """Deterministic safety net: scan the RAW resume text directly for
    known skills, independent of what the LLM managed to extract into the
    structured `skills` field. This is what catches cases like a resume
    listing 'FastAPI, Flask, MySQL, Docker' in a TECHNICAL SKILLS block
    that a small model under-extracted.

    Checks two things, both word-boundary safe (no substring bugs):
      1. Every alias in our known SKILL_ALIASES vocabulary.
      2. Every skill named in `extra_candidates` (typically the job's
         required + nice-to-have skills), so job-specific terms not in our
         alias table (e.g. "LangChain") still get detected if literally
         present in the resume text.
    """
    if not raw_text:
        return []

    text_lower = raw_text.lower()
    found = set()

    for alias, canonical in _ALIAS_TO_CANONICAL.items():
        if skill_present_in_text(alias, text_lower):
            found.add(canonical)

    for skill in extra_candidates:
        if not skill.strip():
            continue
        canonical = normalize_skill(skill)
        if skill_present_in_text(canonical, text_lower):
            found.add(canonical)

    return sorted(found)


def ats_score(resume: dict, job_description: str) -> dict:
    """Weighted ATS score:
      - 45% required skill coverage (alias + semantic matched)
      - 10% nice-to-have skill coverage
      - 15% experience relevance
      - 10% projects relevance (required skills evidenced in project text)
      - 10% education/certifications relevance
      - 10% literal keyword density of required skills in resume text

    Returns a full breakdown so mismatches are debuggable instead of
    hidden behind one number.
    """
    raw_text = resume.get("raw_text", "")
    llm_skills = resume.get("skills", []) or resume.get("normalized_skills", [])
    resume_years = resume.get("total_experience_years")

    job_req = extract_job_requirements(job_description)

    # Supplement whatever the LLM extracted with a deterministic scan of
    # the raw resume text. This is additive only — it never removes a
    # skill the LLM found, it just catches what it missed.
    keyword_skills = _keyword_scan_skills(
        raw_text, job_req.required_skills + job_req.nice_to_have_skills
    )
    resume_skills = list(dict.fromkeys(llm_skills + keyword_skills))

    required_match = _match_skills(resume_skills, job_req.required_skills)
    nice_to_have_match = _match_skills(resume_skills, job_req.nice_to_have_skills)

    if job_req.min_experience_years is None:
        experience_score = 1.0
    elif resume_years is None:
        experience_score = 0.5
    else:
        experience_score = min(1.0, resume_years / max(job_req.min_experience_years, 0.1))

    # Prefer the raw resume text for keyword density too — searching the
    # LLM's JSON output means a missed extraction is invisible here as
    # well, understating the real match.
    resume_text_blob = raw_text.lower() if raw_text else json.dumps(resume).lower()
    if job_req.required_skills:
        hits = sum(
            1 for s in job_req.required_skills
            if skill_present_in_text(normalize_skill(s), resume_text_blob)
        )
        keyword_density = hits / len(job_req.required_skills)
    else:
        keyword_density = 1.0

    projects_score = _score_projects(resume, job_req)
    credentials_score = _score_education_certifications(resume, job_req)

    overall = (
        0.45 * required_match["match_ratio"]
        + 0.10 * nice_to_have_match["match_ratio"]
        + 0.15 * experience_score
        + 0.10 * projects_score
        + 0.10 * credentials_score
        + 0.10 * keyword_density
    )

    all_matched = required_match["matched"] + nice_to_have_match["matched"]
    all_missing = required_match["missing"] + nice_to_have_match["missing"]
    suggestions = _build_suggestions(
        required_match["missing"], experience_score, projects_score, credentials_score
    )

    return {
        # --- Backward-compatible flat fields (old frontend shape) ---
        # Kept so an existing UI reading atsResult.score / .matched_skills /
        # .missing_skills / .recommendation keeps working unchanged.
        # Multiple aliases for the top-line percentage are included because
        # the exact key name the frontend's score header reads is unknown
        # (matched_skills/missing_skills/recommendation are confirmed working,
        # so the header alone must be reading a name not covered yet).
        "score": round(overall * 100, 1),
        "ats_score": round(overall * 100, 1),
        "match_percentage": round(overall * 100, 1),
        "score_percentage": round(overall * 100, 1),
        "compatibility_score": round(overall * 100, 1),
        "matched_skills": all_matched,
        "missing_skills": all_missing,
        "recommendation": " ".join(suggestions),

        # --- Detailed breakdown (new shape) ---
        "overall_score": round(overall * 100, 1),
        "role_title": job_req.role_title,
        "required_skills": {
            "matched": required_match["matched"],
            "missing": required_match["missing"],
            "coverage_pct": round(required_match["match_ratio"] * 100, 1),
        },
        "nice_to_have_skills": {
            "matched": nice_to_have_match["matched"],
            "missing": nice_to_have_match["missing"],
            "coverage_pct": round(nice_to_have_match["match_ratio"] * 100, 1),
        },
        "experience": {
            "resume_years": resume_years,
            "required_years": job_req.min_experience_years,
            "score_pct": round(experience_score * 100, 1),
        },
        "projects": {
            "score_pct": round(projects_score * 100, 1),
        },
        "education_certifications": {
            "score_pct": round(credentials_score * 100, 1),
        },
        "keyword_density_pct": round(keyword_density * 100, 1),
        "suggestions": suggestions,
    }


def _build_suggestions(
    missing_required: List[str],
    experience_score: float,
    projects_score: float = 1.0,
    credentials_score: float = 1.0,
) -> List[str]:
    suggestions = []
    if missing_required:
        suggestions.append(
            f"Add or highlight these required skills if you have them: {', '.join(missing_required)}"
        )
    if experience_score < 0.7:
        suggestions.append(
            "Your listed experience is below the role's requirement — quantify years "
            "explicitly in your resume so it can be parsed correctly."
        )
    if projects_score < 0.5:
        suggestions.append(
            "Add projects that explicitly demonstrate the required skills — recruiters "
            "and ATS systems weigh concrete project evidence heavily."
        )
    if credentials_score < 0.5:
        suggestions.append(
            "Consider adding certifications relevant to the required skills, if you have any."
        )
    if not suggestions:
        suggestions.append("Strong match — no major gaps detected.")
    return suggestions