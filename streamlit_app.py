import streamlit as st
import requests
import os
from dotenv import load_dotenv

# Load .env file (only works locally, not on Cloud Run)
load_dotenv()

# Read from environment (works EVERYWHERE)
API_URL = os.getenv("API_URL")
API_KEY = os.getenv("API_KEY")

# Initialize session state to store chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Create header with title and button
col1, col2 = st.columns([5, 1])
with col1:
    st.title("🤖 RAG Chatbot for IAG PDS")
with col2:
    st.write("")  # Add spacing to align with title
    if st.button("🗑️ Clear"):
        st.session_state.chat_history = []
        st.rerun()

# Chat container with scrolling
chat_container = st.container(height=550)

with chat_container:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # If this is a new conversation, show a welcome message
    if not st.session_state.chat_history:
        with st.chat_message("assistant"):
            st.write("How can I help you? Ask me anything about the IAG Product Disclosure Statement.")

# Get user input
user_query = st.chat_input("Ask a question about the IAG Product Disclosure Statement:")

if user_query:
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Display user message immediately
    with chat_container:
        with st.chat_message("user"):
            st.write(user_query)
    
    # Show spinner while generating response
    with chat_container:
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching document and generating answer..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": user_query},
                        headers={"X-API-Key": API_KEY},  # Add API key header
                        timeout=90
                    )
                    
                    if response.status_code == 200:
                        assistant_response = response.json()["answer"]
                        st.write(assistant_response)
                        
                        # Add assistant response to chat history
                        st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
                    elif response.status_code == 401:
                        error_message = "Authentication failed. Invalid API key."
                        st.error(error_message)
                        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
                    else:
                        error_message = f"Error: {response.status_code} - {response.text}"
                        st.error(error_message)
                        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
                        
                except Exception as e:
                    error_message = f"Connection error: {str(e)}"
                    st.error(error_message)
                    st.session_state.chat_history.append({"role": "assistant", "content": error_message})
    
    # Rerun to persist the conversation
    st.rerun()