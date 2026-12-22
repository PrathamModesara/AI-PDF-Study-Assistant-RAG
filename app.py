
import os

import streamlit as st
import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# ==========================================
# 1. INITIAL CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="AI PDF Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Study Assistant")

st.write(
    "Upload your study PDF and ask questions "
    "based on its content."
)


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


model = load_embedding_model()


# ==========================================
# 3. EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf_text(pdf_file):

    pdf_bytes = pdf_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text().strip()

        if text:
            pages.append({
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


# ==========================================
# 4. SPLIT TEXT INTO CHUNKS
# ==========================================

def create_chunks(
    pages,
    chunk_size=800,
    overlap=120
):

    chunks = []

    step = chunk_size - overlap

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "page": page_data["page"]
                })

            start += step

    return chunks


# ==========================================
# 5. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    return embeddings


# ==========================================
# 6. CREATE FAISS VECTOR INDEX
# ==========================================

def create_vector_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# ==========================================
# 7. RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_chunks(question, top_k=3):

    index = st.session_state.vector_index

    chunks = st.session_state.chunks

    # Convert question into embedding
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(query_embedding)

    # Search FAISS
    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    retrieved = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx != -1:

            retrieved.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return retrieved


# ==========================================
# 8. GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, retrieved_chunks):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:

        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    client = genai.Client(api_key=api_key)

    context = "\n\n".join(
        [
            f"[Page {chunk['page']}]\n{chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
    You are an AI study assistant.

    Answer the user's question using only
    the provided document context.

    Instructions:
    1. Explain in simple language.
    2. Do not invent information.
    3. If the context does not contain the answer,
       clearly say that the information is not
       available in the uploaded document.
    4. Mention the relevant page number in your answer.
    5. Organize the answer using bullet points
       wherever useful.

    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    if not response.text:
        raise ValueError("The LLM returned an empty response.")

    return response.text


# ==========================================
# 9. PDF UPLOAD INTERFACE
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file:

    if st.button("Process PDF"):

        try:

            with st.spinner(
                "Extracting and processing PDF..."
            ):

                pages = extract_pdf_text(
                    uploaded_file
                )

                if not pages:
                    raise ValueError(
                        "No extractable text found in PDF."
                    )

                chunks = create_chunks(pages)

                if not chunks:
                    raise ValueError(
                        "Could not create text chunks."
                    )

                embeddings = generate_embeddings(chunks)

                index = create_vector_index(
                    embeddings
                )

                # Store processed data in session
                st.session_state.chunks = chunks

                st.session_state.vector_index = index

                st.session_state.pdf_name = (
                    uploaded_file.name
                )

                st.session_state.chat_history = []

            st.success(
                f"PDF processed successfully! "
                f"{len(chunks)} chunks created."
            )

        except Exception as error:

            st.error(f"Processing failed: {error}")


# ==========================================
# 10. QUESTION AND ANSWER INTERFACE
# ==========================================

if "chunks" in st.session_state:

    st.divider()

    st.subheader(
        f"Ask questions about: "
        f"{st.session_state.pdf_name}"
    )

    # Display previous conversation
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching document and generating answer..."
                ):

                    retrieved_chunks = retrieve_chunks(
                        question,
                        top_k=3
                    )

                    answer = generate_answer(
                        question,
                        retrieved_chunks
                    )

                st.markdown(answer)

                with st.expander(
                    "View retrieved document sources"
                ):

                    for chunk in retrieved_chunks:

                        st.write(
                            f"Page: {chunk['page']}"
                        )

                        st.write(
                            f"Similarity: "
                            f"{chunk['score']:.4f}"
                        )

                        st.write(chunk["text"])

                        st.divider()

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                st.error(f"Error: {error}")
