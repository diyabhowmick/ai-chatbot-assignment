from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pdf_processor import extract_text_from_pdf
from chatbot import PDFChatbot
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="PDF Chatbot API")

# Global chatbot instance
chatbot = None
pdf_text = ""

class Query(BaseModel):
    question: str

@app.on_event("startup")
async def startup_event():
    """Load PDF on startup"""
    global chatbot, pdf_text
    
    print("=" * 50)
    print("🚀 Starting PDF Chatbot API")
    print("=" * 50)
    
    pdf_path = "sample.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"✗ PDF file not found: {pdf_path}")
        return
    
    # Extract text from PDF
    print(f"📄 Loading PDF: {pdf_path}")
    pdf_text = extract_text_from_pdf(pdf_path)
    
    if not pdf_text:
        print("✗ Failed to extract text from PDF")
        return
    
    # Initialize chatbot
    chatbot = PDFChatbot(pdf_text)
    print("=" * 50)

@app.get("/")
def read_root():
    """Health check endpoint"""
    return {
        "status": "running",
        "message": "PDF Chatbot API is active",
        "pdf_loaded": chatbot is not None
    }

@app.post("/ask")
def ask_question(query: Query):
    """Ask a question based on PDF content"""
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized. PDF may not be loaded.")
    
    try:
        answer = chatbot.ask(query.question)
        return {
            "question": query.question,
            "answer": answer,
            "status": "success"
        }
    except Exception as e:
        print(f"✗ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)