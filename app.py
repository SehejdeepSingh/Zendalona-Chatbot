from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Integer
from sqlalchemy.orm import sessionmaker, declarative_base
import openai
import whisper
from elevenlabs import generate, play

# Initialize FastAPI app
app = FastAPI()

# Database Setup
DATABASE_URL = "postgresql://username:password@localhost/zendalona_db"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# Define Product Model
class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    description = Column(String)

Base.metadata.create_all(bind=engine)

# OpenAI API Key
openai.api_key = "your-openai-api-key"

# Whisper Model for STT
whisper_model = whisper.load_model("base")

# Request Model
class QueryRequest(BaseModel):
    text: str

# GPT-4 Chat API
@app.post("/chat/")
async def chat_with_ai(request: QueryRequest):
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": request.text}]
    )
    return {"response": response["choices"][0]["message"]["content"]}

# Speech-to-Text API
@app.post("/stt/")
async def speech_to_text(audio_file: bytes):
    try:
        result = whisper_model.transcribe(audio_file)
        return {"transcription": result["text"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Text-to-Speech API
@app.post("/tts/")
async def text_to_speech(request: QueryRequest):
    audio = generate(text=request.text, voice="Rachel")
    play(audio)
    return {"message": "Audio played successfully"}

# Product Lookup
@app.get("/product/{product_name}")
async def get_product_info(product_name: str):
    session = SessionLocal()
    product = session.query(Product).filter(Product.name.ilike(f"%{product_name}%")).first()
    session.close()
    if product:
        return {"name": product.name, "description": product.description}
    raise HTTPException(status_code=404, detail="Product not found")
