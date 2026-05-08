import os
import pathlib
from PyPDF2 import PdfReader
import docx
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import streamlit as st
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("GOOGLE_API_KEY not found. Please set it in the .env file.")
    st.stop()
genai.configure(api_key=api_key)

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def get_pdf_text(file):
    text = ""
    try:
        pdf_reader = PdfReader(file)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    except Exception as e:
        st.warning(f"Could not read {file.name}: {e}")
    return text


def get_word_text(file):
    text = ""
    try:
        doc = docx.Document(file)
        for para in doc.paragraphs:
            if para.text:
                text += para.text + "\n"
    except Exception as e:
        st.warning(f"Could not read {file.name}: {e}")
    return text


def extract_text_from_files(files):
    text = ""
    for f in files:
        ext = pathlib.Path(f.name).suffix.lower()
        if ext == ".pdf":
            text += get_pdf_text(f)
        elif ext == ".docx":
            if f.name.endswith(".docx"):
                text += get_word_text(f)
        else:
            st.warning(f"Unsupported file type: {f.name}. Please upload PDF or .docx files.")
    return text

# split text into chunks


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000, chunk_overlap=1000)
    chunks = splitter.split_text(text)
    return chunks  # list of strings

# get embeddings for each chunk


def get_vector_store(chunks):
    if not chunks:
        st.error("No text content found in the uploaded files.")
        return
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    st.success(f"Indexed {len(chunks)} text chunks successfully.")
    
    
    
    






def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """

    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash",
                                   client=genai,
                                   temperature=0.3,
                                   )
    prompt = PromptTemplate(template=prompt_template,
                            input_variables=["context", "question"])
    chain = load_qa_chain(llm=model, chain_type="stuff", prompt=prompt)
    return chain


def clear_chat_history():
    st.session_state.messages = [
        {"role": "assistant", "content": "upload some PDF or Word files and ask me a question"}]


def user_input(user_question):
    if not os.path.exists("faiss_index"):
        st.error("No document index found. Please upload and process files first.")
        return {"output_text": "Please upload and process files first."}

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001")

    try:
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(user_question)

        if not docs:
            return {"output_text": "No relevant documents found for your query."}

        chain = get_conversational_chain()

        response = chain(
            {"input_documents": docs, "question": user_question}, return_only_outputs=True)

        return response
    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "quota" in err_str.lower():
            msg = "Gemini API quota exceeded. The free tier has a limited number of requests per day. Try again later or get a new API key from https://aistudio.google.com/app/apikey"
        else:
            msg = f"An error occurred: {err_str[:200]}"
        st.error(msg)
        return {"output_text": msg}


def main():
    st.set_page_config(
        page_title="Gemini PDF Chatbot",
        page_icon="🤖"
    )

    with st.sidebar:
        st.title("Menu:")
        uploaded_files = st.file_uploader(
            "Upload PDF or Word (.docx) files, then click Submit & Process",
            accept_multiple_files=True,
            type=["pdf", "docx"])
        if st.button("Submit & Process"):
            if not uploaded_files:
                st.warning("Please upload at least one file.")
            else:
                with st.spinner("Processing..."):
                    raw_text = extract_text_from_files(uploaded_files)
                    text_chunks = get_text_chunks(raw_text)
                    if text_chunks:
                        get_vector_store(text_chunks)
                    else:
                        st.error("Could not extract any text from the uploaded files.")

    st.title("Chat with PDF & Word files using Gemini🤖")
    st.write("Welcome to the chat!")
    st.sidebar.button('Clear Chat History', on_click=clear_chat_history)

    # Chat input
    # Placeholder for chat messages

    if "messages" not in st.session_state.keys():
        st.session_state.messages = [
            {"role": "assistant", "content": "upload some PDF or Word files and ask me a question"}]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input():
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

    # Display chat messages and bot response
    if st.session_state.messages[-1]["role"] != "assistant":
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = user_input(prompt)
                placeholder = st.empty()
                if response and 'output_text' in response:
                    full_response = ''
                    for item in response['output_text']:
                        full_response += item
                        placeholder.markdown(full_response)
                    placeholder.markdown(full_response)
                else:
                    full_response = "Sorry, I couldn't process that request."
                    placeholder.markdown(full_response)
        if response:
            message = {"role": "assistant", "content": full_response}
            st.session_state.messages.append(message)


if __name__ == "__main__":
    main()
