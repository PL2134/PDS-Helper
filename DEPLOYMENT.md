# Deployment Guide - RAG PDS Helper

Complete setup and deployment instructions for the RAG PDS Helper chatbot.

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Local Development Setup](#local-development-setup)
3. [Generate FAISS Index](#generate-faiss-index)
4. [Run Locally](#run-locally)
5. [Deploy to GCP Cloud Run](#deploy-to-gcp-cloud-run)
6. [CI/CD Setup with GitHub Actions](#cicd-setup-with-github-actions)
7. [Environment Variables](#environment-variables)
8. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before you begin, ensure you have:

- **Python 3.10+** installed
- **Docker** and Docker Compose
- **Git** for version control
- **GCP Account** with billing enabled
- **gcloud CLI** installed and configured
- **Node.js** (optional, for additional tooling)

### GCP Setup

1. Create a GCP project or use existing one
2. Enable required APIs:
   ```bash
   gcloud services enable run.googleapis.com
   gcloud services enable artifactregistry.googleapis.com
   gcloud services enable aiplatform.googleapis.com
   gcloud services enable cloudbuild.googleapis.com
   ```

3. Set your project ID:
   ```bash
   export PROJECT_ID=your-project-id
   gcloud config set project $PROJECT_ID
   ```

---

## Local Development Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/rag-pds-helper.git
cd rag-pds-helper
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Mac/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# .env file
GCP_PROJECT=your-project-id
GCP_REGION=us-central1
GOOGLE_APPLICATION_CREDENTIALS=/path/to/your/service-account-key.json
```

**Get Service Account Key:**
```bash
# Create service account
gcloud iam service-accounts create local-dev \
  --display-name="Local Development"

# Get email
SA_EMAIL=$(gcloud iam service-accounts list \
  --filter="displayName:Local Development" \
  --format='value(email)')

# Grant Vertex AI permissions
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"

# Create key
gcloud iam service-accounts keys create local-key.json \
  --iam-account=$SA_EMAIL

# Add to .env
echo "GOOGLE_APPLICATION_CREDENTIALS=$(pwd)/local-key.json" >> .env
```

---

## Generate FAISS Index

Before running the application, generate the FAISS vector index:

### Option 1: Using Python Script

```python
# generate_faiss_index.py
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

load_dotenv()

# Load PDF
loader = PyPDFLoader("iag_pds.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# Generate embeddings
embeddings = VertexAIEmbeddings(
    model_name="text-embedding-004",
    project=os.getenv("GCP_PROJECT"),
    location=os.getenv("GCP_REGION")
)

# Create FAISS index
print("Creating FAISS index...")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")
print("✅ FAISS index saved to faiss_index/")
```

Run it:
```bash
python generate_faiss_index.py
```

### Option 2: Using Jupyter Notebook

Open `jupyter_notebooks/rag_iag.ipynb` and run all cells to generate the index.

---

## Run Locally

### Backend (FastAPI)

```bash
# Terminal 1 - Run backend
uvicorn main:app --reload --port 8080
```

The backend API will be available at:
- **API:** http://localhost:8080
- **Docs:** http://localhost:8080/docs

### Frontend (Streamlit)

```bash
# Terminal 2 - Run frontend
export API_URL=http://localhost:8080
streamlit run streamlit_app.py
```

The frontend will open automatically at http://localhost:8501

### Test the Application

1. Open http://localhost:8501
2. Ask a question: "What is a Non-Viability Trigger Event?"
3. Verify you get a response

---

## Deploy to GCP Cloud Run

### Manual Deployment (Quick Test)

#### Deploy Backend

```bash
# Build and deploy backend
gcloud run deploy rag-backend \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --set-env-vars GCP_PROJECT=$PROJECT_ID,GCP_REGION=us-central1

# Get backend URL
BACKEND_URL=$(gcloud run services describe rag-backend \
  --region us-central1 \
  --format 'value(status.url)')

echo "Backend deployed at: $BACKEND_URL"
```

#### Deploy Frontend

```bash
# Build and deploy frontend
gcloud run deploy rag-frontend \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --timeout 300 \
  --set-env-vars API_URL=$BACKEND_URL

# Get frontend URL
FRONTEND_URL=$(gcloud run services describe rag-frontend \
  --region us-central1 \
  --format 'value(status.url)')

echo "Frontend deployed at: $FRONTEND_URL"
```

---

## CI/CD Setup with GitHub Actions

### 1. Create Artifact Registry Repository

```bash
gcloud artifacts repositories create rag-chatbot \
  --repository-format=docker \
  --location=us-central1 \
  --description="RAG Chatbot Docker images"
```

Or use existing repository:
```bash
gcloud artifacts repositories list
```

### 2. Create Service Account for GitHub Actions

```bash
# Create service account
gcloud iam service-accounts create github-actions-deployer \
  --display-name="GitHub Actions Deployer" \
  --project=$PROJECT_ID

# Get service account email
SA_EMAIL=$(gcloud iam service-accounts list \
  --filter="displayName:GitHub Actions Deployer" \
  --format='value(email)')

echo "Service Account: $SA_EMAIL"

# Grant permissions
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/run.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/artifactregistry.admin"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/iam.serviceAccountUser"

gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/cloudbuild.builds.builder"

# Create and download key
gcloud iam service-accounts keys create github-actions-key.json \
  --iam-account=$SA_EMAIL

# Display key (copy this)
cat github-actions-key.json
```

### 3. Add Secrets to GitHub

Go to your GitHub repository:

**Settings → Secrets and variables → Actions → New repository secret**

Add these secrets:

| Secret Name | Value |
|-------------|-------|
| `GCP_SA_KEY` | Entire contents of `github-actions-key.json` |
| `GCP_PROJECT_ID` | Your GCP project ID (e.g., `rag-pds-helper`) |

### 4. Create GitHub Actions Workflow

The workflow file is already at `.github/workflows/deploy.yml`. Verify it exists:

```bash
cat .github/workflows/deploy.yml
```

### 5. Trigger Deployment

```bash
git add .
git commit -m "ci: setup GitHub Actions deployment"
git push origin main
```

Watch deployment progress:
- Go to GitHub → **Actions** tab
- Click on the running workflow
- Monitor logs in real-time

---

## Environment Variables

### Backend (`main.py`)

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `GCP_PROJECT` | GCP Project ID | Yes | None |
| `GCP_REGION` | GCP Region | Yes | `us-central1` |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to service account key (local only) | Local | None |

### Frontend (`streamlit_app.py`)

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `API_URL` | Backend API URL | Yes | `http://localhost:8080` |

### GitHub Actions

| Secret/Variable | Description |
|-----------------|-------------|
| `GCP_SA_KEY` | Service account JSON key |
| `GCP_PROJECT_ID` | GCP project ID |

---

## Troubleshooting

### Local Development Issues

#### "Module not found" Error
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

#### FAISS Index Not Loading
```bash
# Regenerate index
python generate_faiss_index.py
```

#### Vertex AI Authentication Error
```bash
# Check credentials
gcloud auth application-default login

# Or set service account
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json
```

---

### Cloud Run Deployment Issues

#### "Permission Denied" Error
```bash
# Verify service account has correct roles
gcloud projects get-iam-policy $PROJECT_ID \
  --flatten="bindings[].members" \
  --filter="bindings.members:${SA_EMAIL}"
```

#### Cold Start Too Slow
```bash
# Set minimum instances
gcloud run services update rag-backend \
  --region us-central1 \
  --min-instances 1
```

#### Out of Memory Error
```bash
# Increase memory allocation
gcloud run services update rag-backend \
  --region us-central1 \
  --memory 4Gi
```

#### Timeout Error
```bash
# Increase timeout
gcloud run services update rag-backend \
  --region us-central1 \
  --timeout 600
```

---

### GitHub Actions Issues

#### "Secret not found"
- Go to GitHub Settings → Secrets and variables → Actions
- Verify `GCP_SA_KEY` exists and contains full JSON

#### "Image not found in Artifact Registry"
```bash
# Check if repository exists
gcloud artifacts repositories list

# Check if images were pushed
gcloud artifacts docker images list \
  us-central1-docker.pkg.dev/$PROJECT_ID/your-repo-name
```

#### Deployment Fails
- Check GitHub Actions logs for specific error
- Verify service account has all required roles
- Ensure Artifact Registry repository exists

---

## Monitoring & Logs

### View Cloud Run Logs

```bash
# Backend logs
gcloud run services logs read rag-backend --region us-central1 --limit 50

# Frontend logs
gcloud run services logs read rag-frontend --region us-central1 --limit 50

# Tail logs in real-time
gcloud run services logs tail rag-backend --region us-central1
```

### View Deployment Status

```bash
# List all services
gcloud run services list --platform managed

# Describe specific service
gcloud run services describe rag-backend --region us-central1
```

### Check Resource Usage

```bash
# View metrics in Cloud Console
gcloud monitoring dashboards list

# Or go to: 
# https://console.cloud.google.com/run
```

---

## Useful Commands

### Docker

```bash
# Build backend image
docker build -t rag-backend -f Dockerfile .

# Build frontend image
docker build -t rag-frontend -f Dockerfile_streamlit .

# Run backend locally
docker run -p 8080:8080 \
  -e GCP_PROJECT=$PROJECT_ID \
  -e GCP_REGION=us-central1 \
  rag-backend

# Run frontend locally
docker run -p 8501:8080 \
  -e API_URL=http://localhost:8080 \
  rag-frontend
```

### GCP

```bash
# List all Cloud Run services
gcloud run services list

# Delete a service
gcloud run services delete rag-backend --region us-central1

# View service URL
gcloud run services describe rag-backend \
  --region us-central1 \
  --format='value(status.url)'

# Update service configuration
gcloud run services update rag-backend \
  --region us-central1 \
  --memory 4Gi \
  --cpu 4 \
  --min-instances 1
```

---

## Cost Optimization

### Development/Demo

```bash
# Scale to zero when idle (default)
gcloud run services update rag-backend \
  --region us-central1 \
  --min-instances 0 \
  --max-instances 3
```

**Estimated cost:** ~$0-5/month (mostly idle)

### Production

```bash
# Keep 1 instance warm
gcloud run services update rag-backend \
  --region us-central1 \
  --min-instances 1 \
  --max-instances 10
```

**Estimated cost:** ~$30-50/month (1 instance + traffic)

---

## Additional Resources

- [Cloud Run Documentation](https://cloud.google.com/run/docs)
- [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [FastAPI Documentation](https://fastapi.tiangolo.com)
- [Streamlit Documentation](https://docs.streamlit.io)
- [LangChain Documentation](https://python.langchain.com)

---

**Need help?** Open an issue on GitHub or check the troubleshooting section above.