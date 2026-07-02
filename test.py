import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen2.5:1.5b",
        "prompt": "Extract skills from: Python, FastAPI, SQL, Docker",
        "stream": False   # ⭐ IMPORTANT FIX
    }
)

print(response.json()["response"])