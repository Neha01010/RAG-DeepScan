import streamlit as st
import os
from retrieval import deep_scan
from ingestion_pipeline import run_complete_ingestion_pipeline
from guardrails import check_user_input

st.set_page_config(page_title="DeepScan", page_icon="🔍")
st.title("🔍DeepScan")

with st.sidebar:
    st.header("Upload New Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("Ingest Document"):
            with st.spinner("Processing document... this might take a moment!"):
            
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                try:
                    run_complete_ingestion_pipeline(temp_path)
                    st.success(f"Successfully ingested {uploaded_file.name}!")
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)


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
            is_safe, result = check_user_input(prompt)
            if not is_safe:
                response = result
            else:
                response = deep_scan(result)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})