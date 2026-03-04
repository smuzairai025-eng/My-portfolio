from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from rag import PortfolioRag
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (POST, GET, etc.)
    allow_headers=["*"],  # Allows all headers
)

rag=PortfolioRag()

class ChatRequest(BaseModel):
    query: str

@app.post("/api/chat")
async def chat_endpoint(request : ChatRequest):
    try:
        answer=rag.ask_question(request.query)
        return {"response": answer}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))