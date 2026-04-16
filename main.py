from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

pipe = pipeline("text-classification", model="coltekin/berturk-tremo")

class Request(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "API çalışıyor"}

@app.post("/predict")
def predict(req: Request):
    return pipe(req.text)