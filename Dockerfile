# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Only copy requirements first so this layer is cached unless deps change
COPY requirements.txt .

# Install dependencies (cached if requirements.txt hasn't changed)
RUN pip install -r requirements.txt

# Now copy the rest of your source code
COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]