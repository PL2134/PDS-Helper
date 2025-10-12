FROM python:3.11-slim

WORKDIR /app

# Install Streamlit and requests
RUN pip install streamlit==1.42.2 requests==2.32.3

# Copy Streamlit app
COPY streamlit_app.py .

# Expose port 8080 (Cloud Run requirement)
EXPOSE 8080

# Run Streamlit on port 8080
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8080", "--server.address=0.0.0.0"]