import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8080")

# Page config for wider layout
st.set_page_config(
    page_title="RAG Chatbot for IAG PDS",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Custom CSS for better scrolling
st.markdown("""
    <style>
    /* Remove extra padding */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 0;
        max-width: 900px;
        margin: 0 auto;
    }
    
    /* Ensure proper spacing */
    [data-testid="stChatMessageContainer"] {
        padding: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Header with clear button
col1, col2 = st.columns([6, 1])
with col1:
    st.title("🤖 RAG Chatbot for IAG PDS")
with col2:
    st.write("")  # Spacing
    if st.button("🗑️ Clear"):
        st.session_state.chat_history = []
        st.rerun()

# Chat container with scrolling (adjust height as needed)
chat_container = st.container(height=500)

with chat_container:
    if not st.session_state.chat_history:
        with st.chat_message("assistant"):
            st.write("How can I help you? Ask me anything about the IAG Product Disclosure Statement.")
    
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

# User input
user_query = st.chat_input("Ask a question about the IAG Product Disclosure Statement:")

if user_query:
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": user_query},
            timeout=90
        )
        
        if response.status_code == 200:
            assistant_response = response.json()["answer"]
            st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
        else:
            error_message = f"Error: {response.status_code} - {response.text}"
            st.session_state.chat_history.append({"role": "assistant", "content": error_message})
            
    except Exception as e:
        error_message = f"Connection error: {str(e)}"
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
    
    st.rerun()