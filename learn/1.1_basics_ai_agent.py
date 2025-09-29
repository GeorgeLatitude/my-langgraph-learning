# 1.1_basic_ai_agent.py
# ------------------------------------------------------------
# A tiny, self-contained LangChain Execution Layer (LCEL) demo showing:
# 1) PromptTemplate → ChatModel → StrOutputParser
# 2) The three core calls: .invoke(), .batch(), .stream()
# 3) Passing options via RunnableConfig (tags, metadata, etc.)
#
# Setup:
#   pip install -U langchain langchain-core langchain-openai
#   export OPENAI_API_KEY="sk-..."
# Run:
#   1.1_basic_ai_agent.py
# ------------------------------------------------------------

from typing import List, Dict
import os
import sys
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
import asyncio


from dotenv import load_dotenv
load_dotenv()


# Most important components of LangChain:
# 1. prompt = PromptTemplate.from_messages
# 2. llm = ChatOpenAI(model="gpt-5-nano", temperature=1)
# 3. parser = StrOutputParser
# 4. config = RunnableConfig
# 5. chain = prompt | llm | parser



def main():
    # --- Check: API key ---
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)

    # --- 1) Build the smallest LCEL chain ---
    # Prompt → Model → Parser
    # PROMPT TEMPLATE:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a concise assistant. Keep answers short and clear."),
            ("human", "Question: {question}"),
        ]
    )

    # MODEL:
    # Choose a model you have access to (examples: "gpt-4o-mini", "gpt-4o", "gpt-4o-mini-2024-xx-xx")
    # These are kwargs you pass when constructing the LLM/tool. They govern how that component talks to its API:
    # timeout, max_retries, temperature, top_p, model, stop, etc.
    # NOTE: timeouts are model/provider specific; pass here for OpenAI models. e.g. timeout=10
    # NOTE: max_retries is the number of times to retry the request if it fails. e.g. max_retries=3
    llm = ChatOpenAI(model="gpt-5-nano", temperature=1)

    # PARSER:
    # NOTE: look at 1.2_basics_output_parsers.py for more in depth examples of parsers.
    # NOTE: StrOutputParser is a simple parser that returns a string.
    # NOTE: JsonOutputParser is a parser that returns a JSON object.
    # NOTE: PydanticOutputParser is a parser that returns a Pydantic model.
    parser = StrOutputParser()

    # LCEL composition with the | operator
    # this builds (but doesn’t run yet) a single Runnable pipeline by piping the output of each stage into the next:
    chain = prompt | llm | parser

    # --- 2) RunnableConfig: tags, metadata, and other run-level options ---
    # creates a per-call “run context” you pass to .invoke() / .batch() / .stream()
    # It doesn’t change the model’s behavior; it just labels and orchestrates the run.
    # RunnableConfig fields commonly used:
    # - tags:          list[str]     (for tracing/observability)
    # - metadata:      dict[str,any] (extra run context)
    # - run_name:      str           (name visible in traces)
    # - max_concurrency: int         (for .batch/.astream concurrency)
    # - callbacks:     list[BaseCallbackHandler] (advanced)
    config = RunnableConfig(
        tags=["demo", "lcel-basics"],
        metadata={"project": "lcel101", "owner": "@george"},
        run_name="lcel_basics_demo",
        max_concurrency=5, # this is the maximum number of concurrent runs
    )

    # --- 3) The three core calls ---

    # a) .invoke(input) → single result
    # Runs the pipeline once with a single input and returns the final value
    print("\n# ---- INVOKE ----")
    single = chain.invoke({"question": "What is LangChain in one sentence?"}, config=config)
    print(single)

    # b) .batch([inputs]) → list of results
    # Runs the same pipeline many times, once per item in your list of inputs. Returns a list of results in the same order.
    print("\n# ---- BATCH ----")
    inputs: List[Dict[str, str]] = [
        {"question": "Explain LCEL in one line."},
        {"question": "Name two common LangChain components."},
        {"question": "What does a StrOutputParser do?"},
    ]
    batch_outputs = chain.batch(inputs, config=config)
    for i, out in enumerate(batch_outputs, start=1):
        print(f"{i}. {out}")

    # c) .stream(input) → token/patch stream (prints progressively)
    print("\n# ---- STREAM ----")
    print("(streaming) ", end="", flush=True)
    for chunk in chain.stream(
        {"question": "In two sentences, what does streaming do in LCEL?"},
        config=config,
    ):
        # chunk is a string here because our final node is StrOutputParser
        print(chunk, end="", flush=True)
    print("\n(done)")

    # d) Asynchronous versions of invoke, batch, and stream
    # More info: 1.3_async_concurrency_playground.py
    async def demo_async_twins(chain, config):
        print("\n# ---- ASYNC: AINVOKE ----")
        single = await chain.ainvoke({"question": "Async: one-sentence on LangChain?"}, config=config)
        print(single)

        print("\n# ---- ASYNC: ABATCH ----")
        inputs = [
            {"question": "Async: explain LCEL in one line."},
            {"question": "Async: name two LangChain components."},
            {"question": "Async: what does StrOutputParser do?"},
        ]
        # max parallelism for this batch is controlled by config.max_concurrency
        outs = await chain.abatch(inputs, config=config)
        for i, out in enumerate(outs, 1):
            print(f"{i}. {out}")

        print("\n# ---- ASYNC: ASTREAM ----")
        print("(async streaming) ", end="", flush=True)
        async for chunk in chain.astream(
            {"question": "Async: what does streaming do in LCEL? Keep it short."},
            config=config,
        ):
            # chunk is a str because your chain ends with StrOutputParser
            print(chunk, end="", flush=True)
        print("\n(done)")

    # Run the async demo
    asyncio.run(demo_async_twins(chain, config))

    # --- Bonus tips ---
    # - You can pass different config per call (e.g., different tags/metadata).
    # - For timeouts: many providers (like OpenAI) accept a `timeout` argument in the LLM constructor.
    # - For retries/backoff: construct the LLM with max_retries or use callback policies.


if __name__ == "__main__":
    main()
