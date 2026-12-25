
import os
import time

import streamlit as st
import pandas as pd

from dotenv import load_dotenv
from rag_pipeline import RAGPipeline


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="AI PDF Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Study Assistant")
st.caption(
    "Advanced RAG | Multi-PDF | Hybrid Search | Reranking"
)


# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "evaluation_history" not in st.session_state:
    st.session_state.evaluation_history = []


# --------------------------------------------------
# 3. MULTI-PDF UPLOAD
# --------------------------------------------------

st.sidebar.header("📄 Document Management")

uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.sidebar.write("Uploaded documents:")

    for file in uploaded_files:
        st.sidebar.write(f"📄 {file.name}")


# --------------------------------------------------
# 4. PROCESS DOCUMENTS
# --------------------------------------------------

if st.sidebar.button(
    "Process All PDFs",
    use_container_width=True
):

    if not uploaded_files:

        st.sidebar.error("Upload at least one PDF.")

    else:

        try:

            with st.spinner(
                "Processing PDFs and building search indexes..."
            ):

                pipeline = RAGPipeline()

                stats = pipeline.process_pdfs(
                    uploaded_files
                )

                st.session_state.pipeline = pipeline

                st.session_state.chat_history = []
                st.session_state.evaluation_history = []

            st.sidebar.success("PDF processing completed!")

            st.sidebar.metric(
                "Documents",
                stats["documents"]
            )

            st.sidebar.metric(
                "Pages",
                stats["pages"]
            )

            st.sidebar.metric(
                "Text chunks",
                stats["chunks"]
            )

        except Exception as error:

            st.sidebar.error(str(error))


# --------------------------------------------------
# 5. CHECK PROCESSING STATUS
# --------------------------------------------------

pipeline = st.session_state.pipeline

if pipeline is None:

    st.info(
        "Upload your PDF documents from the sidebar "
        "and click Process All PDFs to begin."
    )

    st.stop()


st.success(
    f"Ready! {len(pipeline.sources)} document(s) processed."
)


# --------------------------------------------------
# 6. CREATE APPLICATION TABS
# --------------------------------------------------

chat_tab, evaluation_tab = st.tabs([
    "💬 Ask Documents",
    "📊 RAG Evaluation"
])


# ==================================================
# TAB 1: DOCUMENT CHAT
# ==================================================

with chat_tab:

    st.subheader("Ask questions about your documents")

    st.caption(
        "The assistant searches all processed PDFs "
        "using hybrid retrieval and reranking."
    )

    # Display previous conversations

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                with st.expander("Retrieved Sources"):

                    for source in message.get(
                        "sources", []
                    ):

                        st.markdown(
                            f"**Document:** {source['source']}"
                        )

                        st.write(
                            f"Page: {source['page']}"
                        )

                        st.write(
                            f"Reranker score: "
                            f"{source['rerank_score']:.4f}"
                        )

                        st.write(source["text"])

                        st.divider()

                if "response_time" in message:

                    st.caption(
                        f"Response time: "
                        f"{message['response_time']:.2f} seconds"
                    )

    # New question

    question = st.chat_input(
        "Ask a question about your PDFs..."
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
                    "Searching documents and generating answer..."
                ):

                    start_time = time.perf_counter()

                    # Hybrid search + reranking
                    retrieved_chunks = pipeline.retrieve(
                        question,
                        candidate_k=12,
                        top_k=3
                    )

                    from collections import Counter

                    source_counts = Counter(
                        chunk["source"]
                        for chunk in retrieved_chunks
                    )

                    st.write("Retrieved chunks by document:")

                    st.json(dict(source_counts))

                    # Gemini answer generation
                    answer = pipeline.generate_answer(
                        question,
                        retrieved_chunks
                    )

                    response_time = (
                        time.perf_counter() - start_time
                    )

                st.markdown(answer)

                st.caption(
                    f"Response time: {response_time:.2f} seconds"
                )

                with st.expander("View Retrieved Sources"):

                    for chunk in retrieved_chunks:

                        st.markdown(
                            f"**Document:** {chunk['source']}"
                        )

                        st.write(
                            f"Page: {chunk['page']}"
                        )

                        st.write(
                            f"Reranker score: "
                            f"{chunk['rerank_score']:.4f}"
                        )

                        st.write(chunk["text"])

                        st.divider()

                assistant_message = {
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved_chunks,
                    "response_time": response_time
                }

                st.session_state.chat_history.append(
                    assistant_message
                )

            except Exception as error:

                st.error(f"Error: {error}")


# ==================================================
# TAB 2: RAG EVALUATION
# ==================================================

with evaluation_tab:

    st.subheader("Retrieval Performance Evaluation")

    st.write(
        "Enter a test question and the document page "
        "that contains its relevant information. "
        "The system will measure retrieval performance."
    )

    with st.form("evaluation_form"):

        eval_question = st.text_input(
            "Test question",
            placeholder="What is the difference between list and tuple?"
        )

        expected_source = st.selectbox(
            "Expected source document",
            options=pipeline.sources
        )

        available_pages = sorted({
            chunk["page"]
            for chunk in pipeline.chunks
            if chunk["source"] == expected_source
        })

        expected_page = st.selectbox(
            "Expected relevant page",
            options=available_pages
        )

        top_k = st.slider(
            "Number of retrieved chunks (K)",
            min_value=1,
            max_value=10,
            value=3
        )

        evaluate_button = st.form_submit_button(
            "Evaluate Retrieval"
        )

    if evaluate_button:

        if not eval_question.strip():

            st.warning("Please enter a test question.")

        else:

            try:

                with st.spinner("Evaluating retrieval..."):

                    evaluation = pipeline.evaluate_retrieval(
                        question=eval_question,
                        expected_source=expected_source,
                        expected_page=expected_page,
                        top_k=top_k
                    )

                # Save evaluation result

                result_row = {
                    "Question": eval_question,
                    "Expected Source": expected_source,
                    "Expected Page": expected_page,
                    "Precision@K": evaluation["precision_at_k"],
                    "Recall@K": evaluation["recall_at_k"],
                    "MRR": evaluation["mrr"]
                }

                st.session_state.evaluation_history.append(
                    result_row
                )

                st.success("Evaluation completed!")

                # Display evaluation metrics

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Precision@K",
                    f"{evaluation['precision_at_k']:.3f}"
                )

                col2.metric(
                    "Recall@K",
                    f"{evaluation['recall_at_k']:.3f}"
                )

                col3.metric(
                    "MRR",
                    f"{evaluation['mrr']:.3f}"
                )

                st.subheader("Retrieved Chunks")

                for rank, chunk in enumerate(
                    evaluation["results"],
                    start=1
                ):

                    st.markdown(
                        f"**Rank {rank}: {chunk['source']}**"
                    )

                    st.write(
                        f"Page: {chunk['page']}"
                    )

                    st.write(
                        f"Reranker score: "
                        f"{chunk['rerank_score']:.4f}"
                    )

                    st.write(chunk["text"])

                    st.divider()

            except Exception as error:

                st.error(str(error))


    # ----------------------------------------------
    # EVALUATION HISTORY
    # ----------------------------------------------

    if st.session_state.evaluation_history:

        st.subheader("Evaluation History")

        evaluation_df = pd.DataFrame(
            st.session_state.evaluation_history
        )

        st.dataframe(
            evaluation_df,
            use_container_width=True
        )

        csv_data = evaluation_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Evaluation Results",
            data=csv_data,
            file_name="rag_evaluation_results.csv",
            mime="text/csv"
        )
