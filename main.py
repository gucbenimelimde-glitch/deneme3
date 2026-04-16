from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # ← Bunu ekleyin
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="BERTurk Sentiment API", version="1.1")

# ← Bunu ekleyin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipe = pipeline(
    "text-classification",
    model="coltekin/berturk-tremo",
    device=-1
)

class Request(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "API çalışıyor"}

@app.get("/labels")
def get_labels():
    return {
        "labels": pipe.model.config.id2label,
        "count": len(pipe.model.config.id2label)
    }

@app.get("/info")
def info():
    return {
        "model": "coltekin/berturk-tremo",
        "count": len(pipe.model.config.id2label)
    }

@app.post("/predict")
def predict(req: Request):
    if not req.text.strip():
        return {"error": "Boş metin gönderilemez"}
    result = pipe(req.text)[0]
    return {
        "type": result["label"]
    }
