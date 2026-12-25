# AI PDF Study Assistant – Advanced RAG Pipeline

An AI-powered PDF Study Assistant built using **Retrieval-Augmented Generation (RAG)** that allows users to upload multiple PDF documents, ask questions, retrieve relevant information, and generate context-aware answers using Google's Gemini API.

The project combines semantic search, keyword search, hybrid retrieval, and Cross-Encoder reranking to improve document retrieval and answer relevance. It also supports document-aware retrieval for comparing information across multiple PDFs.

## Project Overview

Reading and searching through lengthy PDF documents can be time-consuming, especially when users need to find specific information across multiple files.

This project addresses that problem by building an intelligent document question-answering system.

Users can upload PDF documents and interact with their contents through a Streamlit chatbot. Instead of relying only on an LLM's existing knowledge, the application retrieves relevant document content and uses it as context to generate answers.

## Key Features

- **Multi-PDF Upload:** Upload and process multiple PDF documents in one session.
- **PDF Text Extraction:** Extract text and page-level information using PyMuPDF.
- **Intelligent Text Chunking:** Divide extracted content into smaller overlapping chunks for efficient retrieval.
- **Semantic Search:** Generate text embeddings using Sentence Transformers and retrieve semantically similar content.
- **Vector Search with FAISS:** Perform efficient similarity search using FAISS.
- **Keyword Search with BM25:** Retrieve relevant content based on keyword matching.
- **Hybrid Search:** Combine semantic and keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Rerank retrieved candidates to improve relevance.
- **Document-Aware Retrieval:** Preserve representation from different documents when answering comparison questions.
- **Context-Grounded Answers:** Generate answers using retrieved document context through Google's Gemini API.
- **Source References:** Display document names and page references associated with retrieved information.
- **Retrieval Evaluation:** Evaluate retrieval performance using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).

## System Architecture

```text
              User
               |
               v
       Streamlit Application
               |
               v
        Upload Multiple PDFs
               |
               v
        PDF Text Extraction
             PyMuPDF
               |
               v
          Text Chunking
        Chunk Size: 800
        Overlap: 120
               |
               v
       Embedding Generation
       Sentence Transformers
       all-MiniLM-L6-v2
               |
               v
        +---------------+
        |               |
        v               v
    FAISS Search     BM25 Search
   Semantic Search  Keyword Search
        |               |
        +-------+-------+
                |
                v
          Hybrid Search
     Reciprocal Rank Fusion
                |
                v
       Cross-Encoder Reranking
                |
                v
       Document-Aware Retrieval
                |
                v
        Relevant PDF Context
                |
                v
        Gemini API (LLM)
                |
                v
        Context-Grounded Answer
                |
                v
       Answer + Source References
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Processing | PyMuPDF |
| Embedding Model | Sentence Transformers |
| Embedding Model Name | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM | Google Gemini API |
| Numerical Processing | NumPy |
| Environment Management | python-dotenv |
| Evaluation | Precision@K, Recall@K, MRR |

## Project Structure

```text
AI-PDF-Study-Assistant-RAG/
│
├── app.py
│   └── Streamlit application and chatbot interface
│
├── rag_pipeline.py
│   └── PDF processing, embeddings, retrieval,
│       hybrid search, reranking and evaluation
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
├── .env
│   └── Gemini API configuration (not committed)
│
└── .gitignore
    └── Files excluded from Git tracking
```

## How the RAG Pipeline Works

### 1. PDF Text Extraction

The application uses PyMuPDF to extract text from uploaded PDF documents.

Extracted information includes:
- PDF document name
- Page number
- Extracted text

### 2. Text Chunking

Extracted text is divided into smaller chunks to make retrieval more effective.

Current configuration:

| Parameter | Value |
|---|---:|
| Chunk Size | 800 characters |
| Chunk Overlap | 120 characters |

Overlapping chunks help preserve contextual continuity between adjacent sections.

### 3. Embedding Generation

The Sentence Transformer model `all-MiniLM-L6-v2` converts text chunks into numerical vector representations.

These embeddings capture semantic information and allow the application to retrieve content based on meaning rather than exact keyword matches.

### 4. Semantic Search Using FAISS

FAISS stores and searches document embeddings.

The application uses:
- `IndexFlatIP`
- Normalized embeddings
- Inner product similarity

With normalized embeddings, inner product similarity corresponds to cosine similarity.

### 5. Keyword Search Using BM25

BM25 retrieves document chunks based on keyword relevance.

This complements semantic search, particularly when questions contain specific technical terms, names, or phrases.

### 6. Hybrid Search Using RRF

The application combines semantic and keyword search results using Reciprocal Rank Fusion.

RRF combines rankings from different retrieval methods to produce a unified candidate list.

### 7. Cross-Encoder Reranking

A Cross-Encoder evaluates the relevance of retrieved question-and-document pairs.

Model used:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

It reranks candidate chunks so that more relevant information can be prioritized before generation.

### 8. Document-Aware Retrieval

For comparison questions, the retrieval process considers chunks from different uploaded documents.

This helps the system retrieve information from multiple PDFs rather than allowing one document to dominate the retrieved context.

### 9. Answer Generation

Retrieved document content is passed to Google's Gemini API.

The LLM generates a response using the supplied context, helping reduce unsupported answers and keeping responses relevant to the uploaded documents.

### 10. Retrieval Evaluation

The project includes retrieval evaluation metrics:

- **Precision@K:** Measures the proportion of retrieved results that are relevant within the selected top K results.
- **Recall@K:** Measures how many relevant results are retrieved from the known relevant set.
- **Mean Reciprocal Rank (MRR):** Measures how highly the first relevant result appears in the ranking.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Google Gemini API key
- Visual Studio Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/PrathamModesara/AI-PDF-Study-Assistant-RAG.git
```

Navigate to the project directory:

```bash
cd AI-PDF-Study-Assistant-RAG
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the Gemini API Key

Create a `.env` file in the project root directory.

Add:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Replace the placeholder with your own API key.

Never upload your `.env` file or expose your API key on GitHub.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Requirements

The project dependencies are:

```text
streamlit
pymupdf
sentence-transformers
faiss-cpu
numpy
google-genai
python-dotenv
rank-bm25
pandas
```

## Example Use Cases

- Summarizing academic PDFs and study materials.
- Asking questions about technical documentation.
- Comparing skills across resumes and interview preparation guides.
- Retrieving specific concepts from multiple PDF files.
- Finding relevant information in lengthy reports.
- Preparing for technical interviews using uploaded learning materials.

## Current Limitations

- The application extracts text from PDFs; scanned documents may require OCR.
- Retrieval quality depends on document quality, chunking, and the relevance of the query.
- Cross-Encoder reranking introduces additional computational overhead.
- Gemini API usage depends on API availability, usage limits, and network connectivity.
- Retrieval evaluation metrics depend on the quality of the supplied relevance ground truth.
- Current evaluation focuses on retrieval performance and does not independently establish answer faithfulness or factual correctness.
- The current implementation is designed as a learning and demonstration project rather than a production-scale document platform.

## Future Enhancements

Potential improvements include:

- Multi-Query Retrieval and Query Expansion.
- Advanced semantic and recursive chunking strategies.
- OCR support for scanned PDF documents.
- Persistent vector database storage.
- Conversation memory for follow-up questions.
- Answer evaluation using faithfulness and answer relevance metrics.
- Retrieval latency and performance monitoring.
- Deployment using cloud infrastructure.
- User authentication and document management.

## Skills Demonstrated

This project demonstrates practical experience in:

**Python Development**
- Python programming
- Modular application development
- API integration
- Environment and dependency management

**Data Science and NLP**
- Text preprocessing
- Text embeddings
- Semantic similarity
- Natural Language Processing
- Information retrieval

**AI and Machine Learning**
- Retrieval-Augmented Generation
- Vector similarity search
- Hybrid retrieval
- Cross-Encoder reranking
- Large Language Model integration
- Model evaluation concepts

**Data Engineering and Application Development**
- PDF data extraction
- Data transformation
- Streamlit application development
- Retrieval pipeline design

## Author

**Pratham Modesara**

Master's Student – Alliance University, Bangalore