# Contextual RAG: An Advanced, Interactive Document Q&A System

<!-- Optional: Add some badges for a professional look -->
![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Status](https://img.shields.io/badge/status-active-brightgreen.svg)

## 1. Introduction

This document provides a detailed technical overview of the Contextual RAG (C-RAG) project. The system is an advanced question-answering agent designed to interact with PDF documents. It addresses two primary limitations of traditional RAG systems: **high initial latency** due to data processing and **query ambiguity** leading to irrelevant results.

To solve these challenges, the project employs a dual-pronged architectural approach:
1.  **Asynchronous Concurrency:** The data ingestion pipeline runs concurrently with the user interaction workflow, eliminating user wait times.
2.  **Stateful Graph Orchestration:** A multi-step, stateful graph built with LangGraph manages the agent's logic, allowing for complex reasoning, human-in-the-loop clarification, and robust error handling.

This report will dissect the system's architecture, data flow, and key components, referencing the implementation found in the source code.

---

## 2. System Architecture

The system is architected around two parallel, asynchronous processes orchestrated by a central control flow in `main.py`.

```mermaid
graph LR
    A[START] --> B(Parse_and_reason_query);
    B --> C{Ask_reason_response};
    C --> D(Generate_search_queries);
    D --> E{wait_for_data};

    subgraph "Data Ingestion (Async)"
        direction LR
        DI1(Analyze Document) --> DI2(Chunk Content) --> DI3(Embed & Store);
    end

    E -- Success --> F(Retrieve_content);
    E -- Failure --> G(fallback);
    F --> H(Generate_answer);
    H --> I[END];
    G --> I;

    style C fill:#f9f,stroke:#333,stroke-width:2px
    style E fill:#f9f,stroke:#333,stroke-width:2px
```

### 2.1. Concurrency Model

The core of the system's responsiveness lies in its use of Python's `asyncio` library. Upon initiation in `main.py::wrapper`, two primary tasks are launched:

1.  **Data Ingestion Task (`ingestion_task`):** A background task is created using `asyncio.create_task(self.crag.data_ingestion(...))`. This task is responsible for the entire data processing pipeline, from document extraction to embedding and storage. It runs on the main event loop without blocking other operations.
2.  **Interaction Workflow (`interact`):** The main coroutine immediately proceeds to execute the LangGraph workflow. This allows the system to engage with the user (e.g., ask clarifying questions) while the data ingestion is still in progress.

A synchronization point is established using `await ingestion_task` within the `interact` function. This point is strategically placed *after* the initial human-in-the-loop phase but *before* the data retrieval step, ensuring maximum efficiency.

### 2.2. State Management and Data Flow

The entire workflow is managed as a state machine, with the state defined by the `OverallState` TypedDict in `src/state.py`. This dictionary acts as a central payload that is passed between nodes, with each node reading from and writing to it. This ensures data consistency and allows for complex, state-dependent logic.

The key data models are:
*   **`InputState`**: Defines the initial input required to start the graph.
*   **`ReasoningQueryPlan` & `SearchQueryPlan`**: Pydantic models used to enforce a structured output from the LLM during the planning and query generation phases.
*   **`OverallState`**: The comprehensive state dictionary that tracks everything from the user query and responses to the retrieved chunks and final answer.

---

## 3. Component Deep Dive

### 3.1. Data Ingestion Pipeline

The ingestion pipeline is a sequence of asynchronous operations designed to process a source PDF and prepare it for retrieval.

#### 3.1.1. Document Extraction (`src/extract.py`)

*   **Service:** `DocumentIntelligenceService`
*   **Functionality:** This class interfaces with the **Azure Document Intelligence** API to extract content from a PDF URL. It is configured to request the output in Markdown format, which preserves structural elements like tables and headings.
*   **Implementation Details:**
    *   Uses `aiohttp` for non-blocking HTTP requests to the Azure endpoint.
    *   Implements a polling mechanism in `_get_analysis_results` to wait for the asynchronous analysis job on Azure's side to complete.
    *   Includes a development-centric caching feature (`_is_prev_analysis_present`) that reads a `result_id` from a local file to avoid re-processing the same document during testing.

#### 3.1.2. Table-Aware Chunking (`src/chunker.py`)

*   **Service:** `TableAwareChunker`
*   **Functionality:** This is a custom chunking strategy designed to handle the Markdown output from Document Intelligence intelligently.
*   **Implementation Details:**
    *   **Parent-Child Strategy:** It first splits the document into large "parent" chunks based on Markdown headings. Oversized parents are further subdivided.
    *   **Table Conversion:** A key feature is its ability to detect HTML tables (`<table>...</table>`) embedded in the Markdown output. The `_convert_html_table_to_markdown` method uses `BeautifulSoup` to parse these HTML snippets and convert them into clean, readable Markdown tables. This ensures that tabular data is preserved correctly in the child chunks.
    *   **Child Chunk Creation:** It creates smaller, fixed-size child chunks (`child_chunk_size`) from the parent chunks, tagging each with metadata linking back to its parent.

#### 3.1.3. Embedding and Storage (`src/contextualRAG.py`)

*   **Functionality:** The `_create_and_store_embeddings` method takes the processed child chunks and stores them in a vector database.
*   **Implementation Details:**
    *   **Embeddings:** Uses the **Cohere Embed v3.0** model via `async_cohere_client` to generate vector embeddings for each child chunk.
    *   **Vector Store:** Connects to a remote **ChromaDB** instance (configured via `.env`) and uses `collection.add()` to upsert the chunks, their embeddings, and associated metadata.

### 3.2. LangGraph Workflow Nodes

The agent's reasoning logic is defined by the nodes in `main.py::build_graph`, with the implementation for each node residing in `src/contextualRAG.py`.

*   **`get_parse_user_query`**:
    *   Uses a Gemini model via `llm_client` to analyze the user's query.
    *   Leverages `PydanticOutputParser` with the `ReasoningQueryPlan` model to force the LLM to generate a structured plan, including `key_concepts` and `reasoning_sub_questions`.

*   **`_human_in_loop`**:
    *   Iterates through the `reasoning_sub_questions` generated by the previous node.
    *   For each question, it calls `langgraph.types.interrupt()`, which pauses the graph's execution and signals to the control loop (`interact` function) that human input is required.

*   **`_generate_search_queries`**:
    *   Takes the original query and the user's answers from the human-in-the-loop step.
    *   Uses an LLM call, guided by the `SEARCH_QUERY_PROMPT` and the `SearchQueryPlan` Pydantic model, to generate a list of diverse, keyword-rich search queries optimized for vector retrieval.

*   **`_retrieve_and_grade`**:
    *   This is a two-stage retrieval process for high accuracy.
    *   **Stage 1 (Retrieval):** Embeds the generated search queries and performs a batch query against ChromaDB to retrieve a set of candidate chunks.
    *   **Stage 2 (Reranking):** Uses the **Cohere Rerank API** to re-order the candidate chunks based on their semantic relevance to the original user query. This is more accurate than relying solely on vector similarity.

*   **`_generate_answer`**:
    *   The final node in the chain. It aggregates the top-ranked chunks from the retrieval step.
    *   It passes the original query and the retrieved context to a powerful generator model (Gemini 2.5 Pro), guided by the `GENERATOR_PROMPT`, to synthesize the final, evidence-based answer.
    *   Includes a simple retry loop to handle transient API failures.

---

## 4. Configuration and Prompts

*   **Configuration (`config/config.py`):** The system uses `pydantic-settings` to manage all external configurations and API keys. Settings are loaded from environment variables (defined in `.env`), providing a clean separation between code and configuration.
*   **Prompt Engineering (`prompts/prompts.py`):** All prompts are centralized in this module. They are designed with clear instructions and few-shot examples (`FEW_SHOT_EXAMPLES`) to guide the LLM's behavior and ensure it produces output in the desired format (often compatible with Pydantic models).

---

## 5. Conclusion

The Contextual RAG project successfully demonstrates an advanced architecture for building responsive and accurate AI agents. By combining asynchronous processing with a stateful, modular graph, it overcomes common RAG limitations and provides a robust framework for interactive document analysis. The custom logic for table-aware chunking and the two-stage retrieval process further enhance the quality and reliability of the generated answers.