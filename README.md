# RAG PDS Helper - AI-Powered Document Q&A System

An enterprise-grade **Retrieval-Augmented Generation (RAG)** chatbot that answers questions about IAG Product Disclosure Statements using **Google Vertex AI**, deployed on **GCP Cloud Run** with automated **CI/CD pipelines**.

![RAG Chatbot Demo](images/pds-helper-gcp.png)
---

## 🌐 Live Demo

**Frontend:** [https://rag-frontend-cicd-p2jdyjgyma-uc.a.run.app/](https://rag-frontend-cicd-p2jdyjgyma-uc.a.run.app/)

**API Docs:** [https://rag-backend-cicd-p2jdyjgyma-uc.a.run.app/docs](https://rag-backend-cicd-p2jdyjgyma-uc.a.run.app/docs) 

---

## 🎯 Overview

This project demonstrates an **end-to-end ML/AI application** built with production-ready practices, showcasing skills in cloud-native deployment, AI/ML integration, containerization, CI/CD automation, and full-stack development.

Organizations need **instant access to critical information** buried in lengthy documents. This chatbot solves that by:
- Answering natural language questions in **<5 seconds**
- Reducing **30%+ of repetitive customer service queries**
- Providing **accurate responses** constrained to document content only
- Scaling **automatically** with Cloud Run's serverless architecture

---

## 🏗️ Architecture

```
┌─────────────┐      HTTPS        ┌──────────────────────────────┐
│   User      │ ────────────────> │   Streamlit UI (Frontend)    │
│  Browser    │ <──────────────── │      (Cloud Run)             │
└─────────────┘      Response     └──────────┬───────────────────┘
                                             │ REST API
                                             │ (Request)
                                             ▼
                                  ┌──────────────────────────────┐
                                  │   FastAPI Backend            │
                                  │      (Cloud Run)             │
                                  │                              │
                                  │  ┌────────────────────────┐  │
                                  │  │   FAISS Vector Store   │  │
                                  │  │   (Loaded in Memory    │  │
                                  │  │   from Docker Image)   │  │
                                  │  └────────────────────────┘  │
                                  │                              │
                                  │  ┌────────────────────────┐  │
                                  │  │   iag_pds.pdf          │  │
                                  │  │   (Bundled in Image)   │  │
                                  │  └────────────────────────┘  │
                                  └──────────┬───────────────────┘
                                             │ Vertex AI
                                             │ API Call
                                             ▼
                                  ┌──────────────────────────────┐
                                  │   Google Vertex AI           │
                                  │   (Managed Service)          │
                                  │                              │
                                  │  • Embeddings API            │
                                  │    (text-embedding-004)      │
                                  │                              │
                                  │  • Gemini 2.5 Flash          │
                                  │    (Response Generation)     │
                                  └──────────────────────────────┘
                                             │ Generated
                                             │ Answer
                                             ▼
                                  ┌──────────────────────────────┐
                                  │   FastAPI Backend            │
                                  │   (Processes Response)       │
                                  └──────────┬───────────────────┘
                                             │ JSON
                                             │ Response
                                             ▼
                                  ┌──────────────────────────────┐
                                  │   Streamlit UI (Frontend)    │
                                  │   (Displays Answer)          │
                                  └──────────────────────────────┘

Request Flow (↓):
1. User asks question via Streamlit UI
2. Frontend sends query to FastAPI backend (REST API)
3. Backend retrieves relevant chunks from FAISS (in-memory)
4. Backend sends chunks + query to Vertex AI Gemini

Response Flow (↑):
5. Gemini generates contextual answer and returns to backend
6. Backend sends JSON response to frontend
7. Frontend displays answer to user
```

---

## 🚀 Tech Stack

### **Backend**
- **Language:** Python 3.10
- **Framework:** FastAPI (REST API)
- **AI/ML:** 
  - Google Vertex AI (Gemini 2.5 Flash for generation)
  - Vertex AI Embeddings (text-embedding-004)
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **Document Processing:** LangChain, PyPDFLoader

### **Frontend**
- **Framework:** Streamlit
- **Language:** Python 3.11

### **DevOps & Infrastructure**
- **Containerization:** Docker (multi-stage builds)
- **Container Registry:** GCP Artifact Registry
- **CI/CD:** GitHub Actions (automated build, push, deploy)
- **Cloud Platform:** Google Cloud Platform
  - Cloud Run (serverless containers)
  - Vertex AI (managed ML APIs)
  - Artifact Registry (Docker image storage)

---

## ✨ Key Features

- **AI-Powered Q&A:** Natural language question answering using Vertex AI Gemini with context-aware responses
- **Semantic Search:** Vector embeddings with FAISS indexing for fast similarity search across 270 document chunks
- **Interactive Chat UI:** Real-time responses with persistent chat history and scrollable message container
- **Production-Ready Deployment:** Microservices architecture with containerized applications and automated CI/CD
- **Serverless Scaling:** Auto-scales 0-10 instances on Cloud Run based on traffic

---

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| **Cold Start Time** | ~15-20 seconds (first request after idle) |
| **Warm Response Time** | 3-5 seconds |
| **Document Size** | 74 pages (IAG PDS) |
| **Vector Chunks** | 270 chunks (chunk_size=1000) |
| **Concurrent Users** | Auto-scales 0-10 instances |
| **API Timeout** | 300 seconds (Cloud Run maximum) |
| **Memory Allocation** | 2GB (backend), 1GB (frontend) |

---

## 🎓 Skills Demonstrated

### **DevOps & Infrastructure**
- Docker containerization with multi-stage builds and optimization
- GCP Cloud Run serverless deployment with auto-scaling
- GCP Artifact Registry for image management and versioning
- GitHub Actions CI/CD pipelines with automated deployments
- Microservices architecture with frontend/backend separation
- Configuration management with environment variables and secrets

### **AI/ML Engineering**
- Vertex AI integration (Gemini API and embeddings)
- Vector databases (FAISS indexing and similarity search)
- LangChain framework for RAG pipelines and document loaders
- Prompt engineering for context-aware generation
- Embeddings optimization with chunking strategies

### **Software Engineering**
- Python with FastAPI, async/await, and type hints
- REST API design with OpenAPI/Swagger documentation
- Frontend development with Streamlit and session state management
- Error handling and graceful degradation
- Comprehensive documentation

### **Cloud & Scalability**
- Serverless deployment patterns
- Resource optimization (memory and CPU allocation)
- Performance tuning (cold start mitigation)
- Multi-region deployment ready architecture

---

## 🚢 Deployment

### **Automated Deployment with GitHub Actions**

Push to `main` branch triggers automatic deployment:

```bash
git add .
git commit -m "feat: your feature description"
git push origin main
```

**The CI/CD pipeline automatically:**
1. Builds Docker images for backend and frontend
2. Tags with commit SHA + latest
3. Pushes to GCP Artifact Registry
4. Deploys to Cloud Run with zero downtime
5. Configures environment variables
6. Outputs deployed URLs

**Pipeline features:**
- Separate build/deploy for frontend & backend
- Image versioning with Git commit SHA
- Automatic environment variable injection
- Rollback capability (previous images retained)

*For detailed setup instructions, deployment configuration, and troubleshooting, see [DEPLOYMENT.md](DEPLOYMENT.md)*

---

## 🔐 Security & Best Practices

- **Secrets Management:** Service account keys via GitHub Secrets with Workload Identity for Vertex AI
- **Input Validation:** Pydantic models for API request validation
- **CORS Configuration:** Enabled for cross-origin requests (currently permissive for demo; restricted to specific origins in production)
- **Error Handling:** Graceful degradation with user-friendly error messages
- **Container Security:** Minimal base images following best practices

---

## 🚀 Future Enhancements

- **Infrastructure as Code:** Terraform for full GCP resource management and multi-environment support
- **Source Citations:** Include page number references in responses for better traceability
- **Multi-document Support:** Allow users to upload custom PDFs via UI
- **Advanced Monitoring:** Cloud Logging, Error Reporting, and distributed tracing with Cloud Trace
- **Response Streaming:** Real-time token-by-token generation for improved UX
- **Authentication:** IAM-based user authentication and API key management

---

## 📚 Documentation

- **[DEPLOYMENT.md](DEPLOYMENT.md)** - Complete setup, installation, and deployment guide

---

**Built with ❤️ using Python, FastAPI, Streamlit, Vertex AI, and GCP Cloud Run**