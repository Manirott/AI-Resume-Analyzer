# 🚀 AI Resume Analyzer & ATS Score Checker

An AI-powered Resume Analyzer that evaluates resumes against job descriptions using **Large Language Models (LLMs)**, **Natural Language Processing (NLP)**, and **semantic skill matching**. The system extracts structured information from resumes, compares it with job requirements, calculates an ATS compatibility score, identifies missing skills, and provides actionable recommendations.

---

## ✨ Features

* 📄 Resume Parsing using LLMs
* 🤖 AI-powered Job Description Analysis
* 🎯 ATS Compatibility Score Calculation
* 🔍 Semantic Skill Matching using Sentence Transformers
* 🧠 Exact + Embedding-based Skill Comparison
* 📊 Skill Gap Analysis
* 💡 Resume Improvement Recommendations
* 📁 PDF Resume Upload Support
* ⚡ FastAPI REST APIs
* 🖥️ Responsive React Frontend
* 🐳 Docker-ready Deployment

---

# 🛠 Tech Stack

## Backend

* Python
* FastAPI
* Pydantic
* Requests
* NumPy

## AI & NLP

* Ollama (Qwen2.5:1.5B)
* Sentence Transformers
* BAAI/bge-small-en-v1.5
* Semantic Embeddings
* Cosine Similarity
* NLP-based Resume Parsing

## Frontend

* React
* HTML
* CSS
* JavaScript

---

# ⚙️ ATS Scoring Methodology

The ATS score is calculated using weighted evaluation criteria:

| Criteria                   | Weight |
| -------------------------- | ------ |
| Required Skills Match      | 45%    |
| Nice-to-Have Skills Match  | 10%    |
| Experience Match           | 15%    |
| Project Relevance          | 10%    |
| Education & Certifications | 10%    |
| Keyword Density            | 10%    |

The system combines:

* Exact Skill Matching
* Alias-based Skill Normalization
* Semantic Embedding Similarity
* LLM-based Resume Understanding

to produce a realistic ATS compatibility score.

---

# 🧠 AI Workflow

1. Upload Resume (PDF)
2. Extract Resume Text
3. Parse Resume using Ollama LLM
4. Extract Job Requirements
5. Normalize Skills
6. Perform Exact Skill Matching
7. Perform Semantic Matching using Sentence Transformers
8. Calculate ATS Score
9. Generate Skill Gap Report
10. Provide Resume Improvement Suggestions

---

# 📂 Project Structure

```
AI-Resume-Analyzer/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── llm.py
│   │   ├── parser.py
│   │   └── routes.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── README.md
└── docker-compose.yml
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/Manirott/AI-Resume-Analyzer.git

cd AI-Resume-Analyzer
```

---

## Backend

```bash
cd backend

pip install -r requirements.txt
```

---

## Install Ollama

Install Ollama from:

https://ollama.com

Pull the model:

```bash
ollama pull qwen2.5:1.5b
```

Start Ollama:

```bash
ollama serve
```

---

## Frontend

```bash
cd frontend

npm install

npm start
```

---

# ▶️ Run Backend

```bash
uvicorn app.main:app --reload
```

Backend:

```
http://localhost:8000
```

Frontend:

```
http://localhost:3000
```

---

# 📌 API Endpoints

### Upload Resume

```
POST /upload-resume
```

Uploads and parses a PDF resume.

---

### ATS Score

```
POST /ats-score
```

Accepts:

* Parsed Resume
* Job Description

Returns:

* ATS Score
* Matched Skills
* Missing Skills
* Recommendations
* Experience Match
* Project Score
* Education Score

---

# 📈 Example Output

```
ATS Score: 82.4%

Matched Skills
✔ Python
✔ FastAPI
✔ Docker
✔ React
✔ LangChain

Missing Skills
✘ Kubernetes
✘ Redis
✘ OAuth2

Recommendation

• Highlight Kubernetes experience
• Add cloud deployment projects
• Include certifications related to AI
```

---

# 🔍 Key Highlights

* LLM-powered resume understanding
* Semantic embedding-based skill matching
* Reduced false positives through skill normalization
* JSON-constrained LLM outputs
* In-memory embedding caching
* Production-ready FastAPI architecture
* Modular and extensible design

---

# 📚 Future Enhancements

* Multiple resume comparison
* Multi-language resume support
* Recruiter dashboard
* Resume ranking system
* Cover letter generation
* Job recommendation engine
* Interview question generation
* Vector database integration
* Authentication and user accounts
* Cloud deployment

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push the branch
5. Open a Pull Request

---

# 📄 License

This project is intended for educational and portfolio purposes. Feel free to modify and extend it for your own learning or projects.

---

# 👨‍💻 Author

**Manikandan D**

* LinkedIn: https://linkedin.com/in/mani-sdev
* GitHub: https://github.com/Manirott
* Portfolio: https://manirott.github.io/Myportfolio
