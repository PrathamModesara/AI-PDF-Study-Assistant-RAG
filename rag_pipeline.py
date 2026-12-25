
import os
import re

import fitz
import faiss
import numpy as np
import streamlit as st

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai


# --------------------------------------------------
# 1. LOAD PRETRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


class RAGPipeline:

    def __init__(self):

        self.embedding_model = load_embedding_model()
        self.reranker = load_reranker()

        self.chunks = []
        self.vector_index = None
        self.bm25 = None
        self.sources = []

        self.chunk_size = 800
        self.chunk_overlap = 120

    # --------------------------------------------------
    # 2. TEXT TOKENIZATION
    # --------------------------------------------------

    @staticmethod
    def tokenize(text):

        return re.findall(r"\b\w+\b", text.lower())

    # --------------------------------------------------
    # 3. EXTRACT TEXT FROM MULTIPLE PDF FILES
    # --------------------------------------------------

    def extract_pdfs(self, uploaded_files):

        pages = []

        for uploaded_file in uploaded_files:

            file_bytes = uploaded_file.getvalue()

            pdf = fitz.open(
                stream=file_bytes,
                filetype="pdf"
            )

            try:

                for page_number, page in enumerate(pdf, start=1):

                    text = page.get_text("text").strip()

                    if text:

                        pages.append({
                            "source": uploaded_file.name,
                            "page": page_number,
                            "text": text
                        })

            finally:
                pdf.close()

        return pages

    # --------------------------------------------------
    # 4. CREATE CHUNKS WITH OVERLAP
    # --------------------------------------------------

    def create_chunks(self, pages):

        chunks = []

        step = self.chunk_size - self.chunk_overlap

        for page in pages:

            text = page["text"]

            for start in range(0, len(text), step):

                end = start + self.chunk_size

                chunk_text = text[start:end].strip()

                if not chunk_text:
                    continue

                chunks.append({
                    "chunk_id": len(chunks),
                    "source": page["source"],
                    "page": page["page"],
                    "text": chunk_text
                })

                if end >= len(text):
                    break

        return chunks

    # --------------------------------------------------
    # 5. GENERATE EMBEDDINGS
    # --------------------------------------------------

    def generate_embeddings(self, chunks):

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        faiss.normalize_L2(embeddings)

        return embeddings

    # --------------------------------------------------
    # 6. BUILD FAISS VECTOR INDEX
    # --------------------------------------------------

    def build_vector_index(self, embeddings):

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)

        return index

    # --------------------------------------------------
    # 7. BUILD BM25 KEYWORD INDEX
    # --------------------------------------------------

    def build_bm25_index(self, chunks):

        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        return BM25Okapi(tokenized_documents)

    # --------------------------------------------------
    # 8. PROCESS MULTIPLE PDF DOCUMENTS
    # --------------------------------------------------

    def process_pdfs(self, uploaded_files):

        if not uploaded_files:
            raise ValueError("Please upload at least one PDF.")

        pages = self.extract_pdfs(uploaded_files)

        if not pages:
            raise ValueError(
                "No extractable text found in the uploaded PDFs."
            )

        chunks = self.create_chunks(pages)

        if not chunks:
            raise ValueError("No text chunks were generated.")

        embeddings = self.generate_embeddings(chunks)

        self.vector_index = self.build_vector_index(
            embeddings
        )

        self.bm25 = self.build_bm25_index(chunks)

        self.chunks = chunks

        self.sources = list(
            dict.fromkeys(
                chunk["source"]
                for chunk in chunks
            )
        )

        return {
            "documents": len(self.sources),
            "pages": len(pages),
            "chunks": len(chunks)
        }

    # --------------------------------------------------
    # 9. FAISS SEMANTIC SEARCH
    # --------------------------------------------------

    def semantic_search(self, question, candidate_k):

        query_embedding = self.embedding_model.encode(
            [question],
            convert_to_numpy=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        faiss.normalize_L2(query_embedding)

        scores, indices = self.vector_index.search(
            query_embedding,
            min(candidate_k, self.vector_index.ntotal)
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            if index == -1:
                continue

            results.append({
                "chunk_id": int(index),
                "score": float(score)
            })

        return results

    # --------------------------------------------------
    # 10. BM25 KEYWORD SEARCH
    # --------------------------------------------------

    def keyword_search(self, question, candidate_k):

        tokens = self.tokenize(question)

        scores = self.bm25.get_scores(tokens)

        top_indices = np.argsort(scores)[::-1][
            :candidate_k
        ]

        results = []

        for index in top_indices:

            if scores[index] <= 0:
                continue

            results.append({
                "chunk_id": int(index),
                "score": float(scores[index])
            })

        return results

    # --------------------------------------------------
    # 11. RECIPROCAL RANK FUSION
    # --------------------------------------------------

    def hybrid_search(
        self,
        question,
        candidate_k=12,
        rrf_constant=60
    ):

        semantic_results = self.semantic_search(
            question,
            candidate_k
        )

        keyword_results = self.keyword_search(
            question,
            candidate_k
        )

        fused_scores = {}

        # Add semantic ranking scores
        for rank, result in enumerate(
            semantic_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (rrf_constant + rank)
            )

        # Add BM25 ranking scores
        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + 1 / (rrf_constant + rank)
            )

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        return [
            {
                **self.chunks[chunk_id],
                "rrf_score": fused_scores[chunk_id]
            }
            for chunk_id in ranked_ids
        ]

    # --------------------------------------------------
    # 12. CROSS-ENCODER RERANKING
    # --------------------------------------------------

    def rerank(
        self,
        question,
        candidates,
        top_k=3
    ):

        if not candidates:
            return []

        pairs = [
            (question, chunk["text"])
            for chunk in candidates
        ]

        scores = self.reranker.predict(pairs)

        for chunk, score in zip(candidates, scores):

            chunk["rerank_score"] = float(score)

        reranked = sorted(
            candidates,
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked[:top_k]

    # --------------------------------------------------
    # 13. DETECT DOCUMENT COMPARISON QUESTIONS
    # --------------------------------------------------

    @staticmethod
    def is_comparison_question(question):

        comparison_keywords = [
            "compare",
            "comparison",
            "versus",
            "vs",
            "difference",
            "differences",
            "contrast",
            "between",
            "compared with",
            "compare with"
        ]

        question = question.lower()

        return any(
            keyword in question
            for keyword in comparison_keywords
        )

    # --------------------------------------------------
    # 14. DOCUMENT-AWARE RETRIEVAL
    # --------------------------------------------------

    def retrieve(
        self,
        question,
        candidate_k=12,
        top_k=3
    ):

        if not self.chunks or self.vector_index is None:
            raise ValueError("Please process PDFs first.")

        # Identify comparison questions
        comparison_mode = self.is_comparison_question(
            question
        )

        # NORMAL QUESTION:
        # Use the original hybrid retrieval pipeline

        if not comparison_mode:

            candidates = self.hybrid_search(
                question,
                candidate_k
            )

            return self.rerank(
                question,
                candidates,
                top_k
            )

        # COMPARISON QUESTION:
        # Search across the complete document collection

        candidates = self.hybrid_search(
            question,
            candidate_k=len(self.chunks)
        )

        # Group retrieved chunks by PDF filename

        documents = {}

        for chunk in candidates:

            source = chunk["source"]

            if source not in documents:
                documents[source] = []

            documents[source].append(chunk)

        selected_chunks = []

        # Retrieve the best chunk from each document

        for source, source_candidates in documents.items():

            best_chunk = self.rerank(
                question,
                source_candidates,
                top_k=1
            )

            selected_chunks.extend(best_chunk)

        # Identify already selected chunks

        selected_ids = {
            chunk["chunk_id"]
            for chunk in selected_chunks
        }

        # Find remaining candidates

        remaining_candidates = [
            chunk
            for chunk in candidates
            if chunk["chunk_id"] not in selected_ids
        ]

        # Fill remaining slots with globally relevant chunks

        remaining_slots = max(
            0,
            top_k - len(selected_chunks)
        )

        if remaining_slots > 0:

            additional_chunks = self.rerank(
                question,
                remaining_candidates,
                top_k=remaining_slots
            )

            selected_chunks.extend(additional_chunks)

        # Sort selected chunks by Cross-Encoder score

        selected_chunks = sorted(
            selected_chunks,
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # If there are more documents than top_k,
        # preserve one result for every document.

        return selected_chunks

    # --------------------------------------------------
    # 15. GENERATE ANSWER USING GEMINI
    # --------------------------------------------------

    def generate_answer(self, question, retrieved_chunks):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing from your .env file."
            )

        if not retrieved_chunks:
            return (
                "I could not find relevant information "
                "in the uploaded documents."
            )

        client = genai.Client(api_key=api_key)

        context = ""

        for index, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):

            context += (
                f"\nSource {index}: {chunk['source']}\n"
                f"Page: {chunk['page']}\n"
                f"Content: {chunk['text']}\n"
            )

        prompt = f"""
You are an AI document study assistant.

Answer the user's question using only the
information provided in the retrieved context.

Instructions:

1. Do not invent information.
2. If the context does not contain the answer,
   clearly say that the information was not found
   in the retrieved context.
3. Explain the answer in simple language.
4. Use bullet points when appropriate.
5. Mention the source document and page number
   when using information from the context.

6. For comparison questions:
   - Compare information from each available document.
   - Identify matching skills and overlapping topics.
   - Identify topics that appear in one document
     but not the other.
   - Explain important differences.
   - Organize the answer under clear headings.
   - Use a comparison table when appropriate.

7. Do not claim that a document lacks information
   simply because that information was not retrieved.
   Clearly distinguish missing evidence from missing content.

8. Do not assume that a skill is present in a resume
   unless it appears in the retrieved text.

Retrieved Context:
{context}

User Question:
{question}

Answer:
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    # --------------------------------------------------
    # 16. RETRIEVAL EVALUATION
    # --------------------------------------------------

    def evaluate_retrieval(
        self,
        question,
        expected_source,
        expected_page,
        top_k=3
    ):

        results = self.retrieve(
            question,
            candidate_k=12,
            top_k=top_k
        )

        # Use exactly the first K results for evaluation

        results = results[:top_k]

        # Ground-truth chunks:
        # All chunks from the expected source and page

        relevant_ids = {
            chunk["chunk_id"]
            for chunk in self.chunks
            if (
                chunk["source"] == expected_source
                and chunk["page"] == expected_page
            )
        }

        if not relevant_ids:

            raise ValueError(
                "No chunks match the expected source and page. "
                "Check your evaluation labels."
            )

        retrieved_ids = [
            chunk["chunk_id"]
            for chunk in results
        ]

        relevant_ranks = [
            rank
            for rank, chunk_id in enumerate(
                retrieved_ids,
                start=1
            )
            if chunk_id in relevant_ids
        ]

        relevant_retrieved = len(relevant_ranks)

        precision = relevant_retrieved / top_k

        recall = (
            relevant_retrieved / len(relevant_ids)
        )

        reciprocal_rank = (
            1 / relevant_ranks[0]
            if relevant_ranks
            else 0.0
        )

        return {
            "precision_at_k": precision,
            "recall_at_k": recall,
            "mrr": reciprocal_rank,
            "results": results
        }
