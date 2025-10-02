# LangChain 80/20 To-Do (the essentials)

> Goal: be dangerous fast—know how to compose prompts + models + tools + retrieval with LCEL, and ship something testable.

## 0) Setup & mental model
- ✅ Install minimal packages
  - Python: `pip install langchain langchain-core langchain-openai` (+ any tool/vector deps later)
- ✅ Set API keys via env vars (e.g., `OPENAI_API_KEY`)
- [ ] **Mental model:** everything is a *Runnable*; compose with `|` (LCEL).

---

## 1) LCEL basics (compose chains)
-✅  Build the smallest chain:
  - `PromptTemplate` → `ChatModel` → `StrOutputParser`
- ✅  Learn the 3 core calls:
  - `.invoke(input)`, `.batch([inputs])`, `.stream(input)`
- ✅  Pass options with `RunnableConfig` (timeouts, tags, metadata)


2) Prompts & variables (the glue)
✅ Use ChatPromptTemplate with named vars ({var}) and role messages
✅ Keep system instructions short & testable
✅ Externalize prompts for iteration (constants/file)

3) Output parsing (route-able results)
✅  Use StrOutputParser for text
✅  Use structured outputs for reliability: JsonOutputParser or PydanticOutputParser
[] Validate & handle parse errors (fallbacks)

4) Tools / function calling (the “act” part)
✅ Define tools with @tool (type hints = schema)
✅ Bind tools to the model: llm.bind_tools([my_tool])
✅ Read tool_calls from the model output; execute; append results back to messages
✅ Keep tools idempotent and fast; log inputs/outputs


5) Retrieval / RAG (the 20% you’ll use 80% of the time)
[] Load chunks → embed → store (pick any vector store you like)
[] Build a retriever with as_retriever(k=...)
[] Compose: user question → retrieve → stuff into prompt → model
[] Add a simple relevance filter (score threshold or top-k)
[] Cache embeddings locally to speed up dev

✅ Phase 1: Converting PDF to LLM readable (learn 1.7_PDF_to_MD)

✅ Phase 2: Simple PDF Loading into context (learn/1.8_RAG_pdf_loading.py)
- Load PDF as raw text (no chunking yet) (file in learn/RAG_documents directory)
- I would like to use 
- Simple keyword search (not semantic)
- Basic question-answering CLI (building on top of 1.1_basics_ai_agent.py)

Phase 3: Vector Store Integration (learn/1.9_RAG_vector_store.py)
- Break documents into smaller pieces
- Add vector database for efficient retrieval
- Implement similarity-based retrieval

6) Memory (only when needed)
[] Prefer stateless first; add memory second
[] Use RunnableWithMessageHistory for chat threads
[] Summarize/trim messages if they get long

7) Streaming, tracing, observability
✅ Use .stream() to render tokens progressively
[] Turn on tracing (e.g., LangSmith) to inspect runs & latency
[] Tag important nodes with config={"tags": [...]}

8) Testing & eval (tight loop)
[] Freeze a small eval set of inputs (YAML/JSON)
[] Script a quick batch() run to compare prompts/models
[] Log failures; add assertions for structured outputs
[] Seed simple regression checks before refactors

9) Errors, retries, timeouts
[] Wrap critical runnables with retries/backoff
[] Set per-call timeouts in RunnableConfig
[] Handle provider errors gracefully (fallback model/tool)

10) Project hygiene
[] Keep prompts, tools, retrievers modular (small files)
[] Add a .env and README with run instructions
[] Pin minimal versions; lock when deploying
[] Capture a few “golden” traces for future debugging


Quick checklist to ship a v0
[] One LCEL chain runs locally
[] One tool wired & executed end-to-end
[] A tiny RAG path (k=3–5), no fancy re-rank yet
[] Structured output for at least one step
[] Streaming + basic tracing on
[] 10-case batch test that passes


NEXT: Move to prebuilt components
https://docs.langchain.com/oss/python/langgraph/prebuilts