# LangGraph 80/20 To-Do (intermediate) — multi-agent systems

> Goal: take your LangChain basics (LCEL, tools, RAG) and wire **durable, multi-agent graphs** with state, supervision, and human-in-the-loop.

---

## learn tiktoken to dynamically calculate token count before seding to ai model?

## 0) Prereqs & mental model
- [ ] Install: `pip install langgraph langchain-core langchain-openai` (+ your vector store/tools)
- [ ] **Graph mental model:** *state* flows through *nodes* via *edges*; nodes read/write state.
- [ ] **Agents = nodes** (planner/actor/critic), **Tools = side effects**, **Checkpointer = durability**, **Thread = per-conversation state**.

---

## 1) Project bootstrap
- [ ] Create a `graph/` package: `state.py`, `nodes/`, `tools/`, `memory/`, `app.py`
- [ ] Put prompts/constants in files; import into nodes (avoid giant monoliths)
- [ ] Add `.env` + `README` with quickstart/run commands

---

## 2) Define a minimal typed state (schema first)
- [ ] Start tiny: `messages`, `goal`, `plan`, `scratch`, `final`, `route`, `done: bool`
- [ ] Keep keys **non-overlapping** between parallel branches to avoid merge conflicts
- [ ] Add `meta` (run id, user id, cost/latency budget) for governance

---

## 3) Build core nodes (single-agent loop)
- [ ] **Planner node:** reads `messages/goal` → writes `plan` and `route` (e.g., "tool" | "answer" | "delegate")
- [ ] **Tool node:** executes tool calls (idempotent, retryable) → writes results to `messages/scratch`
- [ ] **Answer node:** compresses current context → writes `final`, sets `done=True`
- [ ] **Router:** conditional edge on `route` to pick next node

> Tip: keep each node pure except for tools; return **delta** updates to state.

---

## 4) Wire control flow (edges)
- [ ] `planner -> tools` if tool_calls; `planner -> answer` if none
- [ ] `tools -> planner` (loop) until `done=True` or **step limit** reached
- [ ] Add a **step counter**; hard-stop with a helpful message on overflow

---

## 5) Durability & threads
- [ ] Enable a **checkpointer** (start with local/SQLite)
- [ ] Use **thread IDs** (one per conversation) and **resumability** (“time travel” if available)
- [ ] Store small **run snapshots** before/after tool nodes for auditability

---

## 6) Human-in-the-loop (interrupts)
- [ ] Insert an **approval gate** before high-risk tools (e.g., external API write)
- [ ] Interrupt returns a “question for user” and **pauses**; resume on answer
- [ ] Capture user decisions in state (`approvals` list) for traceability

---

## 7) Multi-agent patterns (pick one)
- [ ] **Supervisor-Workers:** one router agent assigns tasks to specialist nodes; workers post results → supervisor decides next step
- [ ] **Planner-Executor-Critic:** planner proposes steps → executor acts (tools) → critic reviews/edits → loop or finalize
- [ ] **Debate/Consensus:** two agents produce answers → arbiter selects or blends
- [ ] **Hierarchical:** high-level planner spawns **subgraphs** (subtasks) and aggregates outcomes

> Start with **Supervisor-Workers**; easiest to reason about and extend.

---

## 8) Tools & side-effects (safe & fast)
- [ ] Define tools with clear schemas; ensure **idempotency** (safe to retry)
- [ ] Centralize tool execution in one node; **log** inputs/outputs
- [ ] Add **rate limits**, **timeouts**, and **circuit breakers** for flaky vendors

---

## 9) Memory & knowledge
- [ ] Separate **ephemeral** (messages/scratch) vs **long-term** (summaries, facts)
- [ ] Add a **summarizer node** to compress history periodically
- [ ] For long-term memory, write **distilled facts** to a vector store with sources

---

## 10) RAG inside the graph
- [ ] Build a LangChain `retriever` (k=3–5) and wrap as a **retrieval node**
- [ ] Planner sets `need_retrieval=True` → route to retriever → inject context → back to planner
- [ ] Keep **context windows small**; cite sources in `final`

---

## 11) Streaming, events, UX
- [ ] Stream **token outputs** from answer/planner nodes to UI
- [ ] Emit **progress events** (“planned step”, “executed tool”, “awaiting approval”)
- [ ] Surface **thread resume points** (“Continue from Step 5”)

---

## 12) Observability
- [ ] Turn on tracing (tags: `node=planner`, `tool=web`, `thread_id=...`)
- [ ] Log **latency**, **token/cost**, **tool error rates** per node
- [ ] Capture **golden runs** for future diffing

---

## 13) Reliability (the guardrails)
- [ ] Retries with jitter on **tool nodes**; short circuit on known fatal errors
- [ ] **Timeouts** per node; escalate to fallback node on expiry
- [ ] **Step limits** + **cost/latency budgets** enforced via state
- [ ] Validate structured outputs (JSON schema / Pydantic) before routing

---

## 14) Testing & evaluation
- [ ] Unit-test each node with **frozen inputs** and mocked LLM/tool outputs
- [ ] Graph **simulation harness**: feed canned queries; assert route/steps/final
- [ ] Snapshot tests: restore from checkpointer; ensure deterministic resumes
- [ ] Track **task success** and **tool precision/recall** on a small eval set

---

## 15) Performance tips
- [ ] **Early exit** if confidence high; otherwise loop
- [ ] Batch vector queries; cache hot retrievals
- [ ] Parallelize independent worker nodes (then **merge** deterministically)
- [ ] Trim messages aggressively; summarize on a schedule

---

## 16) Security & governance
- [ ] Wrap tools with **allow-lists** and argument validators
- [ ] Redact PII before logging; encrypt checkpointer at rest if needed
- [ ] Per-tenant thread isolation; include `tenant_id` in state keys

---

## 17) Minimal skeleton (glue it together)
- [ ] Define `State` (TypedDict or dataclass)
- [ ] Implement `planner_node(state)`, `tools_node(state)`, `answer_node(state)`
- [ ] Create graph, add nodes, set entry/finish points, add conditional edges
- [ ] Compile with a **checkpointer**; run with a `thread_id`
- [ ] Add one **interrupt** and one **retrieval** hop; verify loop & finalize

---

## 18) Ship a V1
- [ ] One supervisor + two workers + retrieval
- [ ] Checkpointing on; interrupt before external writes
- [ ] Streaming + traces visible
- [ ] 10-case eval set green; cost/latency within budget
