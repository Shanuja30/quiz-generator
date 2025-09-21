# backend/main.py

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import pdfplumber
import uuid
import requests
import os
from dotenv import load_dotenv
import json

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# -------------------- Load environment variables --------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Groq API key not found in .env file")

GROQ_API_URL = "https://api.groq.com/v1/completions"  # Update with actual endpoint

# -------------------- FastAPI App --------------------
app = FastAPI()

# -------------------- Initialize Vector DB --------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="quiz_chunks",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"  # Persistent storage
)

# Store quizzes in memory
quizzes = {}

# -------------------- Helper Functions --------------------

def extract_text_from_pdf(file: UploadFile):
    text = ""
    with pdfplumber.open(file.file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

def add_chunks_to_chroma(chunks):
    vectorstore.add_texts(chunks)
    vectorstore.persist()  # Save embeddings to disk

def retrieve_chunks(query, top_k=5):
    docs = vectorstore.similarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]

def parse_quiz_response(response_text):
    """Safely parse Groq API response"""
    try:
        data = json.loads(response_text)
        for q in data:
            q.setdefault("question", "")
            q.setdefault("options", [])
            q.setdefault("correct_answer", "")
            q.setdefault("explanation", "")
        return data
    except:
        return [{"question": response_text, "options": [], "correct_answer": "", "explanation": ""}]

# -------------------- Groq API --------------------

def generate_quiz_with_dynamic_retrieval(num_questions=5):
    quiz_data = []
    for i in range(num_questions):
        # Retrieve top relevant chunks for each question
        top_chunks = retrieve_chunks(f"Question {i+1}", top_k=5)
        context = "\n".join(top_chunks)
        
        prompt = f"""
        Generate 1 multiple-choice quiz question with 4 options, correct answer, and explanation
        based on the following text:

        {context}
        """
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {"prompt": prompt, "max_tokens": 300}

        response = requests.post(GROQ_API_URL, json=data, headers=headers)
        result = response.json()
        quiz_text = result.get("choices", [{}])[0].get("text", "")
        
        question_data = parse_quiz_response(quiz_text)[0]
        quiz_data.append(question_data)
    return quiz_data

# -------------------- API Endpoints --------------------

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    # 1. Extract text
    text = extract_text_from_pdf(file)
    
    # 2. Chunk text
    chunks = chunk_text(text)
    
    # 3. Add chunks to Chroma vector DB
    add_chunks_to_chroma(chunks)
    
    # 4. Generate quiz via Groq API with dynamic retrieval
    quiz_data = generate_quiz_with_dynamic_retrieval(num_questions=5)
    
    # 5. Store quiz in memory
    quiz_id = str(uuid.uuid4())
    quizzes[quiz_id] = quiz_data
    
    return {
        "message": "PDF processed. Quiz generated.",
        "quiz_id": quiz_id,
        "quiz": quiz_data
    }

@app.post("/submit-quiz/{quiz_id}")
def submit_quiz(quiz_id: str, answers: dict):
    quiz = quizzes.get(quiz_id, [])
    if not quiz:
        return JSONResponse(status_code=404, content={"error": "Quiz not found"})

    feedback = []
    correct_count = 0
    user_answers = answers.get("answers", [])

    for i, q in enumerate(quiz):
        user_answer = user_answers[i] if i < len(user_answers) else None
        correct_answer = q.get("correct_answer")
        explanation = q.get("explanation")
        is_correct = (user_answer == correct_answer)
        if is_correct:
            correct_count += 1
        feedback.append({
            "question": q.get("question"),
            "user_answer": user_answer,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "explanation": explanation
        })

    score = round((correct_count / max(len(quiz),1)) * 100, 2)
    return {
        "score": score,
        "feedback": feedback
    }
