# AI-Powered PDF Study Assistant using RAG

An intelligent PDF question-answering application built using **Retrieval-Augmented Generation (RAG)**. The application allows users to upload PDF documents, ask questions about their content, and receive context-aware answers using semantic search and Google's Gemini API.

## Project Overview

The AI PDF Study Assistant helps users understand and revise information from lengthy PDF documents without manually searching through every page.

It uses a Retrieval-Augmented Generation pipeline to retrieve relevant text from uploaded documents and provide answers based on the extracted context.

## Key Features

- **PDF Upload:** Upload PDF documents through an interactive Streamlit interface.
- **Text Extraction:** Extract textual content from PDF documents using PyMuPDF.
- **Text Chunking:** Divide extracted content into smaller overlapping text chunks.
- **Embedding Generation:** Convert text chunks into numerical vector representations using Sentence Transformers.
- **Semantic Search:** Find relevant document sections using FAISS vector similarity search.
- **AI-Powered Answers:** Generate context-aware answers using Google's Gemini API.
- **Source References:** Display relevant page numbers and retrieved text chunks.
- **Interactive Chatbot:** Ask multiple questions about the uploaded PDF through a Streamlit interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Pretrained embedding model |
| FAISS | Vector similarity search |
| Google Gemini API | AI-powered answer generation |
| NumPy | Numerical operations |
| python-dotenv | Environment variable management |

## System Architecture

```text
             User
              |
              v
       Streamlit Interface
              |
              v
         Upload PDF
              |
              v
        Text Extraction
          (PyMuPDF)
              |
              v
         Text Chunking
       (Chunk + Overlap)
              |
              v
       Embedding Generation
   (Sentence Transformers)
              |
              v
          FAISS Index
              |
              |
       User Question
              |
              v
       Query Embedding
              |
              v
       Semantic Retrieval
              |
              v
      Relevant Text Chunks
              |
              v
       Context Augmentation
              |
              v
        Gemini API (LLM)
              |
              v
        Generated Answer
              |
              v
        Streamlit Chat UI
```

## Project Structure

```text
AI-PDF-Study-Assistant-RAG/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-PDF-Study-Assistant-RAG.git
```

### 2. Navigate to the Project Directory

```bash
cd AI-PDF-Study-Assistant-RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API Key

Create a `.env` file in the project root directory.

Add your API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

**Important:** Never share or upload your `.env` file to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the Streamlit application.
2. Upload a PDF document.
3. Click the Process PDF button.
4. Wait for text extraction, chunking, and embedding generation.
5. Enter a question related to the uploaded document.
6. The system retrieves the most relevant text chunks using FAISS.
7. Gemini generates an answer based on the retrieved context.
8. Review the generated answer and its source page references.

## Example Questions

Using a Python interview preparation PDF, users can ask:

- What is the difference between a list and a tuple?
- Explain the LEGB rule in Python.
- How do Python generators work?
- What is NumPy broadcasting?
- Explain the difference between `loc` and `iloc` in pandas.
- How can I find the second-largest unique number in Python?

## RAG Pipeline Explanation

**1. Document Loading**

PyMuPDF extracts text and page information from the uploaded PDF.

**2. Text Chunking**

The extracted text is divided into smaller chunks with overlapping content to preserve context between sections.

**3. Embedding Generation**

Sentence Transformers converts each chunk into a 384-dimensional vector using `all-MiniLM-L6-v2`.

**4. Vector Indexing**

FAISS stores the vectors and enables efficient similarity-based retrieval.

**5. Semantic Retrieval**

The user's question is converted into an embedding, and FAISS retrieves the most relevant document chunks.

**6. Context Augmentation**

The retrieved chunks are added to the prompt along with the user's question.

**7. Answer Generation**

Google Gemini generates a response using the retrieved document context.

## Current Limitations

- The current implementation processes and stores the vector index in application memory.
- The PDF needs to be processed again after restarting the application.
- Answer quality depends on document quality and retrieval relevance.
- The application currently focuses on text-based PDFs; scanned documents may require OCR.
- The application uses a pretrained embedding model rather than fine-tuning it on a custom dataset.

## Future Improvements

- Support multiple PDF documents simultaneously.
- Add persistent vector storage using ChromaDB or FAISS index files.
- Implement hybrid search using BM25 and semantic retrieval.
- Add OCR support for scanned PDF documents.
- Implement RAG evaluation using retrieval and answer-quality metrics.
- Add conversation memory and document-level filtering.
- Deploy the application using Streamlit Community Cloud or another hosting platform.

## Skills Demonstrated

- Python Programming
- Natural Language Processing (NLP)
- Generative AI
- Retrieval-Augmented Generation (RAG)
- Vector Embeddings
- Semantic Search
- FAISS Vector Database
- API Integration
- Streamlit Development
- AI Application Development

## Author

**Pratham Modesara**

Master's Student | Alliance University, Bangalore

---
