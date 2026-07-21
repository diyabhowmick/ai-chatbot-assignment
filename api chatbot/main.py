from fastapi import FastAPI
from pydantic import BaseModel
from api_loader import fetch_api_data
from chatbot import OfflineHFAPIChatbot

app = FastAPI(title="Offline API Chatbot (Hugging Face)")

chatbot = None

class Query(BaseModel):
    question: str

@app.on_event("startup")
def startup():
    global chatbot
    print("🚀 Loading API data...")
    api_data = fetch_api_data()
    chatbot = OfflineHFAPIChatbot(api_data)

@app.post("/ask")
def ask_question(query: Query):
    answer = chatbot.ask(query.question)
    return {
        "question": query.question,
        "answer": answer
    }
