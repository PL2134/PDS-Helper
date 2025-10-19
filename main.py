from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_google_vertexai import VertexAIEmbeddings, ChatVertexAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
from typing import Optional


# Load environment variables
load_dotenv()

# API Key for authentication - REQUIRED
API_KEY = os.getenv("API_KEY")
if not API_KEY:
    print("❌ ERROR: API_KEY environment variable is not set!")
    print("Please set API_KEY in your .env file or environment variables")
    sys.exit(1)

# Initialize FastAPI app
app = FastAPI(
    title="RAG PDS Helper API",
    description="RAG chatbot for IAG Product Disclosure Statements",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for RAG components
retriever = None
llm = None
rag_chain = None

# Pydantic models for request/response
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    question: str

class HealthResponse(BaseModel):
    status: str
    message: str

# API Key dependency
async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Verify API key from request header"""
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Include X-API-Key header."
        )
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )
    return x_api_key

# Serve the favicon so the browser doesn't return a 404 when requesting /favicon.ico
@app.get("/favicon.ico")
async def favicon():
    return FileResponse("favicon.ico")

# Initialize RAG components on startup
@app.on_event("startup")
async def initialize_rag():
    """Initialize RAG components when the app starts"""
    global retriever, llm, rag_chain
    
    try:
        print("🚀 Initializing RAG components...")
        
        # Initialize Vertex AI embeddings (enterprise-grade)
        embeddings = VertexAIEmbeddings(
            model_name="text-embedding-004",
            project=os.getenv("GCP_PROJECT"),
            location=os.getenv("GCP_REGION", "us-central1")
        )
        print("✅ Vertex AI Embeddings initialized")
        
        # Check if FAISS index exists, if not create it
        if os.path.exists("faiss_index"):
            print("📂 Loading existing FAISS index...")
            vectorstore = FAISS.load_local(
                "faiss_index", 
                embeddings, 
                allow_dangerous_deserialization=True
            )
        else:
            print("📄 Creating FAISS index from PDF...")
            # Load and process PDF
            loader = PyPDFLoader("iag_pds.pdf")
            documents = loader.load()
            
            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
            docs = text_splitter.split_documents(documents)
            
            # Create vectorstore
            vectorstore = FAISS.from_documents(documents=docs, embedding=embeddings)
            
            # Save for future use
            vectorstore.save_local("faiss_index")
            print("💾 FAISS index created and saved")
        
        # Create retriever
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}
        )
        print("✅ Retriever initialized")
        
        # Initialize Vertex AI LLM (enterprise-grade)
        llm = ChatVertexAI(
            model="gemini-2.5-flash", 
            temperature=0.2,
            max_tokens=None,
            project=os.getenv("GCP_PROJECT"),
            location=os.getenv("GCP_REGION", "us-central1")
        )
        print("✅ Vertex AI LLM initialized (using gemini-2.5-flash)")
        
        # Create RAG chain
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        print("✅ RAG chain initialized")
        
        print("🎉 RAG initialization complete!")
        
    except Exception as e:
        print(f"❌ Error initializing RAG: {e}")
        raise

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "healthy",
        "message": "RAG PDS Helper API is running. Visit /docs for API documentation."
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint - no auth required"""
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    return {
        "status": "healthy",
        "message": "RAG system is operational"
    }

@app.post("/ask", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def ask_question(query: QueryRequest):
    """
    Ask a question about the IAG PDS document
    
    Requires API key in X-API-Key header
    
    - **question**: The question to ask about the document
    """
    if rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized. Please try again later."
        )
    
    if not query.question or len(query.question.strip()) == 0:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        # Get answer from RAG chain
        response = rag_chain.invoke({"input": query.question})
        
        return {
            "answer": response["answer"],
            "question": query.question
        }
        
    except Exception as e:
        print(f"Error processing question: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )

@app.get("/info")
async def get_info():
    """Get information about the API"""
    return {
        "name": "RAG PDS Helper",
        "version": "2.0.0",
        "description": "RAG chatbot for IAG Product Disclosure Statements",
        "document": "IAG PDS",
        "model": "gemini-2.5-flash",
        "embeddings": "text-embedding-004",
        "vector_store": "FAISS",
        "platform": "Google Cloud Vertex AI",
        "authentication": "API Key required for /ask endpoint"
    }

# For local development
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)