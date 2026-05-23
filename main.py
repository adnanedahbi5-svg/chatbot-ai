from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
from typing import List
import os

# Load environment variables
load_dotenv()

app = FastAPI()

# Groq client (free, no credit card needed)
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

# -----------------------------
# Models
# -----------------------------

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]


# -----------------------------
# Routes
# -----------------------------

@app.get("/")
async def root():
    return {
        "message": "FastAPI chatbot running — powered by Groq / LLaMA 3.3 70b"
    }


@app.post("/chat")
async def chat(request: ChatRequest):

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": m.role,
                    "content": m.content
                }
                for m in request.messages
            ],
            temperature=0.7,
            max_tokens=1024,
        )

        ai_reply = response.choices[0].message.content

        return {
            "reply": ai_reply
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Groq error: {str(e)}"
        )