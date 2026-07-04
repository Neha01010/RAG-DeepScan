import streamlit as st
import os
from retrieval import ask_study_buddy
from ingestion_pipeline import run_complete_ingestion_pipeline # Assuming this function exists

st.set_page_config(page_title="DeepScan", page_icon="🔍")
st.title("🔍DeepScan")

# --- Sidebar for Ingestion ---
with st.sidebar:
    st.header("Upload New Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("Ingest Document"):
            with st.spinner("Processing document... this might take a moment!"):
                # Save uploaded file temporarily to disk so your pipeline can read it
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                # Call your ingestion pipeline[cite: 2]
                try:
                    run_complete_ingestion_pipeline(temp_path)
                    st.success(f"Successfully ingested {uploaded_file.name}! 🎉")
                finally:
                    # Clean up the temp file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your document..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ask_study_buddy(prompt) #[cite: 1]
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})