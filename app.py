# filename: app.py
from pathlib import Path

from fastapi import FastAPI, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, Column, Integer, String, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# -------------------------------------------------
# 1️⃣ FastAPI init + SQLAlchemy setup
# -------------------------------------------------
app = FastAPI(title="Smart FAQ Chatbot")

DB_PATH = Path(__file__).with_name("faq.db")
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# -------------------------------------------------
# 2️⃣ DB model – stores question, answer and its embedding
# -------------------------------------------------
class Faq(Base):
    __tablename__ = "faqs"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(String, index=True, nullable=False)
    answer = Column(String, nullable=False)
    # Embeddings are stored as JSON lists of floats.
    embedding = Column("embedding_json", JSON, nullable=True)

Base.metadata.create_all(bind=engine)

# -------------------------------------------------
# 3️⃣ Load the sentence‑transformers model (once)
# -------------------------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"        # 384‑dim embeddings, fast & good enough for demo
encoder = SentenceTransformer(MODEL_NAME)

# -------------------------------------------------
# 4️⃣ Pydantic schemas
# -------------------------------------------------
class FaqCreate(BaseModel):
    question: str
    answer: str

class FaqOut(BaseModel):
    id: int
    question: str
    answer: str

    class Config:
        from_attributes = True   # Pydantic v2

class ChatIn(BaseModel):
    message: str

class ChatOut(BaseModel):
    answer: str
    source_question: str | None = None

# -------------------------------------------------
# 5️⃣ Helper: cosine similarity
# -------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two 1‑D numpy arrays."""
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# -------------------------------------------------
# 6️⃣ Dependency – DB session
# -------------------------------------------------
def get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


# -------------------------------------------------
# 7️⃣ Endpoints
# -------------------------------------------------

@app.post("/faq", response_model=FaqOut, summary="Add a new FAQ entry")
def add_faq(faq: FaqCreate, db: Session = Depends(get_db)):
    """Embed the question, store Q/A in the DB."""
    # 1️⃣ Encode question
    emb = encoder.encode(faq.question, convert_to_numpy=True).tolist()  # JSON‑serialisable

    # 2️⃣ Persist
    new_faq = Faq(question=faq.question, answer=faq.answer, embedding=emb)
    db.add(new_faq)
    db.commit()
    db.refresh(new_faq)
    return new_faq


@app.get("/faq", response_model=list[FaqOut], summary="List all stored FAQs")
def list_faqs(db: Session = Depends(get_db)):
    return db.query(Faq).all()


def semantic_search(db: Session, query: str, top_n: int = 1) -> list[tuple[float, Faq]]:
    """Find the most similar FAQ entries to the user query."""
    q_emb = encoder.encode(query, convert_to_numpy=True)
    rows = db.query(Faq).all()
    if not rows:
        return []

    scores: list[tuple[float, Faq]] = []
    for row in rows:
        if row.embedding is None:
            continue
        emb = np.asarray(row.embedding, dtype=np.float32)
        sim = cosine_similarity(q_emb, emb)
        scores.append((sim, row))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_n]


@app.post("/chat", response_model=ChatOut, summary="Chat with the FAQ bot")
def chat(message: ChatIn, db: Session = Depends(get_db)):
    """Return the best‑matching answer or a fallback."""
    matches = semantic_search(db, message.message, top_n=1)

    if matches and matches[0][0] > 0.55:
        faq = matches[0][1]
        return ChatOut(
            answer=faq.answer,
            source_question=faq.question,
        )
    else:
        return ChatOut(
            answer="I’m sorry, I don’t have an answer for that in my FAQ knowledge base.",
            source_question=None,
        )