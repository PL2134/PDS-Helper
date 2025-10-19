from fastapi import FastAPI, HTTPException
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
from google.cloud import storage
import os
import tempfile
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="RAG PDS Helper API (GCS Storage)",
    description="RAG chatbot for IAG Product Disclosure Statements with Cloud Storage",
    version="3.0.0"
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
        print("🚀 Initializing RAG components with GCS storage...")
        
        # Initialize Vertex AI embeddings (enterprise-grade)
        embeddings = VertexAIEmbeddings(
            model_name="text-embedding-004",
            project=os.getenv("GCP_PROJECT"),
            location=os.getenv("GCP_REGION", "us-central1")
        )
        print("✅ Vertex AI Embeddings initialized")
        
        # GCS configuration
        bucket_name = os.getenv("GCS_BUCKET", "rag-pds-helper-faiss-indices")
        index_path = os.getenv("FAISS_INDEX_PATH", "iag_pds")
        pdf_path = os.getenv("PDF_PATH", "iag_pds.pdf")
        
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        
        # Create temp directory
        temp_dir = tempfile.mkdtemp()
        local_index_path = os.path.join(temp_dir, "faiss_index")
        os.makedirs(local_index_path, exist_ok=True)
        
        # Check if FAISS index exists in GCS
        print(f"🔍 Checking for FAISS index in gs://{bucket_name}/{index_path}")
        index_exists = False
        blobs = list(bucket.list_blobs(prefix=index_path))
        
        # Look for .faiss or .pkl files
        for blob in blobs:
            if blob.name.endswith('.faiss') or blob.name.endswith('.pkl'):
                index_exists = True
                break
        
        if index_exists:
            # Download existing index from GCS
            print(f"📦 Downloading FAISS index from gs://{bucket_name}/{index_path}")
            for blob in blobs:
                filename = os.path.basename(blob.name)
                if filename:  # Skip directory entries
                    local_file = os.path.join(local_index_path, filename)
                    blob.download_to_filename(local_file)
                    print(f"  ✓ Downloaded {filename}")
            
            # Load the index
            vectorstore = FAISS.load_local(
                local_index_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
            print("✅ FAISS index loaded from GCS")
        
        else:
            # Index doesn't exist - create it!
            print(f"📄 No FAISS index found in GCS. Creating new index from {pdf_path}...")
            
            # Check if PDF exists in GCS
            pdf_blob = bucket.blob(pdf_path)
            
            if not pdf_blob.exists():
                raise FileNotFoundError(
                    f"❌ PDF not found: gs://{bucket_name}/{pdf_path}\n"
                    f"Please upload PDF to GCS first:\n"
                    f"gsutil cp your-file.pdf gs://{bucket_name}/{pdf_path}"
                )
            
            # Download PDF from GCS
            local_pdf_path = os.path.join(temp_dir, "document.pdf")
            pdf_blob.download_to_filename(local_pdf_path)
            print(f"✅ Downloaded PDF from GCS")
            
            # Load and process PDF
            loader = PyPDFLoader(local_pdf_path)
            documents = loader.load()
            print(f"✅ Loaded {len(documents)} pages from PDF")
            
            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            docs = text_splitter.split_documents(documents)
            print(f"✅ Split into {len(docs)} chunks")
            
            # Create vectorstore
            print("🔧 Creating FAISS index (this may take 2-5 minutes)...")
            vectorstore = FAISS.from_documents(documents=docs, embedding=embeddings)
            
            # Save locally first
            vectorstore.save_local(local_index_path)
            print("✅ FAISS index created locally")
            
            # Upload to GCS
            print(f"📤 Uploading FAISS index to gs://{bucket_name}/{index_path}/")
            for filename in os.listdir(local_index_path):
                local_file = os.path.join(local_index_path, filename)
                if os.path.isfile(local_file):
                    blob = bucket.blob(f"{index_path}/{filename}")
                    blob.upload_from_filename(local_file)
                    print(f"  ✓ Uploaded {filename}")
            
            print("✅ FAISS index uploaded to GCS")
        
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
        import traceback
        traceback.print_exc()
        raise

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "healthy",
        "message": "RAG PDS Helper API (GCS Storage) is running. Visit /docs for API documentation."
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    return {
        "status": "healthy",
        "message": "RAG system is operational"
    }

@app.post("/ask", response_model=QueryResponse)
async def ask_question(query: QueryRequest):
    """
    Ask a question about the IAG PDS document
    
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
        "name": "RAG PDS Helper (GCS Storage)",
        "version": "3.0.0",
        "description": "RAG chatbot for IAG Product Disclosure Statements with Cloud Storage",
        "document": "IAG PDS",
        "model": "gemini-2.5-flash",
        "embeddings": "text-embedding-004",
        "vector_store": "FAISS (from GCS)",
        "platform": "Google Cloud Vertex AI",
        "storage": "Google Cloud Storage"
    }

# For local development
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)