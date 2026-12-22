# 🔬 ResearchPilot — Agentic AI Research Assistant

**ResearchPilot** is an AI-powered research assistant that autonomously explores topics, searches the web, analyzes academic research papers, and generates structured, evidence-based research reports.

Built using **LangGraph, Gemini, RAG, PostgreSQL, pgvector, FastAPI, and React**, ResearchPilot combines agentic workflows with document intelligence to make research more efficient and accessible.

## 🌐 Live Application

- **Frontend:** [ResearchPilot](https://researchpilot-frontend-kw039jyzc-sreelakshmi079s-projects.vercel.app/)
- **Backend API:** https://researchpilot-hfxn.onrender.com
- **API Documentation:** https://researchpilot-hfxn.onrender.com/docs
- **Backend Repository:** [ResearchPilot](https://github.com/SREELAKSHMI079/ResearchPilot)
- **Frontend Repository:** [ResearchPilot Frontend](https://github.com/SREELAKSHMI079/ResearchPilot-Frontend)

## ✨ Key Features

### 1. Agentic Web Research
- Autonomous research using LangGraph.
- Web search integration through Tavily.
- Multi-step tool execution and reasoning.
- Structured research report generation.
- Gemini as the primary LLM with Groq fallback.

### 2. PDF Intelligence and RAG
- Upload academic research papers in PDF format.
- Extract text and page-level metadata using PyPDF.
- Split documents into overlapping text chunks.
- Generate semantic embeddings using Google's Gemini Embedding API.
- Store and retrieve embeddings using PostgreSQL and pgvector.
- Perform similarity-based document retrieval.
- Answer questions using relevant document context.

### 3. Comprehensive Document Analysis
Generate structured research analysis covering:
- Research objectives and problem statements.
- Methodologies and approaches.
- Key findings and contributions.
- Limitations.
- Research gaps.
- Future research directions.

### 4. Persistent Conversation History
- Store research sessions and messages in PostgreSQL.
- Retrieve previous conversations.
- Maintain session-based research context.

### 5. Production Deployment
- React frontend deployed on Vercel.
- FastAPI backend deployed on Render.
- Neon PostgreSQL database with pgvector.
- GitHub Actions CI pipeline.
- Automated testing with pytest.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[React Frontend - Vercel] --> B[FastAPI Backend - Render]

    B --> C[LangGraph Agent]
    C --> D[Gemini LLM]
    C --> E[Groq Fallback]
    C --> F[Tavily Web Search]

    B --> G[RAG Pipeline]
    G --> H[PDF Text Extraction]
    H --> I[Text Chunking]
    I --> J[Gemini Embeddings]
    J --> K[PostgreSQL + pgvector]

    G --> K
    K --> L[Semantic Retrieval]
    L --> D

    B --> M[Conversation Service]
    M --> N[Neon PostgreSQL]
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | React, TypeScript, Vite |
| Agent Orchestration | LangGraph |
| LLM | Google Gemini, Groq |
| Web Search | Tavily |
| RAG | Retrieval-Augmented Generation |
| Embeddings | Gemini Embedding API |
| Vector Database | PostgreSQL, pgvector |
| ORM | SQLAlchemy |
| PDF Processing | PyPDF |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Backend Hosting | Render |
| Frontend Hosting | Vercel |
| Database Hosting | Neon |

## 📂 Backend Project Structure

```text
ResearchPilot/
│
├── app/
│   ├── api.py
│   │
│   ├── models/
│   │   ├── conversation.py
│   │   └── document_chunk.py
│   │
│   ├── services/
│   │   ├── database.py
│   │   ├── embedding_service.py
│   │   ├── vector_store.py
│   │   ├── rag_service.py
│   │   ├── research_service.py
│   │   └── conversation_service.py
│   │
│   └── tools/
│       └── document_search.py
│
├── tests/
├── .github/
│   └── workflows/
├── requirements.txt
├── .python-version
└── README.md
```

## ⚙️ Local Setup

### Prerequisites

- Python 3.11+
- Node.js and npm (for the frontend)
- PostgreSQL with pgvector
- Gemini API key
- Tavily API key
- Groq API key (for fallback functionality)

### 1. Clone the backend repository

```bash
git clone https://github.com/SREELAKSHMI079/ResearchPilot.git
cd ResearchPilot
```

### 2. Create a virtual environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the backend root directory.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_configured_gemini_model

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_configured_groq_model

TAVILY_API_KEY=your_tavily_api_key

DATABASE_URL=postgresql+psycopg2://username:password@localhost:5433/researchpilot
```

Never commit your `.env` file or expose API credentials.

### 5. Configure PostgreSQL

Ensure PostgreSQL is running with the pgvector extension installed.

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

The application uses 768-dimensional embeddings.

### 6. Start the backend

```bash
uvicorn app.api:app --reload
```

Backend runs locally at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome and status |
| GET | `/health` | Backend and database health |
| POST | `/research` | Execute agentic research |
| GET | `/sessions` | Retrieve research sessions |
| GET | `/sessions/{session_id}` | Retrieve conversation history |
| POST | `/documents/upload` | Upload and process PDF |
| POST | `/documents/ask` | Ask questions about a document |
| POST | `/documents/analyze` | Generate document analysis |

## 🧪 Testing

ResearchPilot includes automated tests for its core backend functionality.

Run the test suite:

```bash
pytest -v
```

**Current verified test result: 17 passed.**

GitHub Actions automatically executes the tests on pushes and pull requests to the main branch.

## 🚀 Deployment Architecture

| Component | Platform |
|---|---|
| Frontend | Vercel |
| Backend | Render |
| Database | Neon PostgreSQL |
| Vector Search | pgvector |
| CI Pipeline | GitHub Actions |

The frontend communicates with the backend through the `VITE_API_BASE_URL` environment variable.

## 🔮 Future Improvements

- Advanced research paper comparison.
- Improved retrieval evaluation and reranking.
- More comprehensive citation verification.
- Streaming agent responses.
- Research report export to PDF.
- Improved document management and multi-document research.
- Expanded automated integration and performance testing.

## 👩‍💻 Author

**Sreelakshmi A**

Computer Science Engineering — AI & ML

[GitHub](https://github.com/SREELAKSHMI079)

---

*ResearchPilot — Turning complex research into structured intelligence.*
