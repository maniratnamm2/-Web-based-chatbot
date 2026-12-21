# -Web-based-chatbot
<img width="611" height="511" alt="image" src="https://github.com/user-attachments/assets/36ed4fe7-1cf2-4d50-a51b-33a6b869f58a" />
<!-- filename: README.md -->
# Smart FAQ Chatbot (FastAPI + Sentence‑Transformers)

A lightweight, fully‑functional chatbot that answers user questions by **semantic search** over a stored FAQ knowledge base.

---

## 📦 Overview

| Component | Tech |
|-----------|------|
| **Backend** | FastAPI (Python) |
| **Database** | SQLite (SQLAlchemy) – embeddings stored as JSON |
| **Embeddings** | `sentence‑transformers/all‑MiniLM‑L6‑v2` (384‑dim) |
| **Similarity** | Cosine similarity (Python/NumPy) |
| **Frontend** | Static HTML + vanilla JS (runs against the FastAPI `/chat` endpoint) |

The system:

1. **Stores** FAQ question/answer pairs.
2. **Encodes** each question into a vector.
3. When a user asks a query, it **encodes** the query and returns the best‑matching answer if the similarity exceeds a configurable threshold (default 0.55).

---

## 🚀 Quick start

```bash
# 1️⃣ Clone / create the project folder
mkdir smart-faq && cd smart-faq

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ (Optional) Seed the database with sample FAQs
python - <<'PY'
from app import encoder, Faq, SessionLocal
db = SessionLocal()
examples = [
    ("How do I reset my password?",
     "Use the 'Forgot Password' link on the login page and follow the email instructions."),
    ("What are your opening hours?",
     "Mon‑Fri 9 AM‑6 PM, Sat 10 AM‑2 PM, Sun closed."),
    ("How can I contact support?",
     "Email support@example.com or call +1‑555‑123‑4567."),
    ("How do I update my billing info?",
     "Go to Settings → Billing → Update Card/Address."),
]
for q, a in examples:
    emb = encoder.encode(q, convert_to_numpy=True).tolist()
    db.add(Faq(question=q, answer=a, embedding=emb))
db.commit()
db.close()
print("FAQs seeded.")
PY

# 4️⃣ Start the FastAPI server
uvicorn app:app --reload
#   → http://127.0.0.1:8000
