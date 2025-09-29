# 1.3_async_concurrency_playground.py
# -----------------------------------------------------------------------------
# A playground to *see* how async concurrency works with LangChain Runnables.
#
# Modes demonstrated (select via --mode):
#   A) batch      -> Concurrent, ordered batch (awaits all; order preserved)
#   B) staggered  -> Many single calls; print results as they finish (as_completed)
#   C) compare    -> Run different models in parallel (model comparison)
#   D) stream     -> Stream multiple requests concurrently (interleaved tokens)
#
# Setup:
#   python -m venv .venv && source .venv/bin/activate
#   pip install -U langchain langchain-core langchain-openai python-dotenv
#   export OPENAI_API_KEY="sk-..."  # or put it in a .env file
#
# Examples:
#   python 1.3_async_concurrency_playground.py --mode batch
#   python 1.3_async_concurrency_playground.py --mode staggered --max-concurrency 10
#   python 1.3_async_concurrency_playground.py --mode compare --model1 gpt-4o-mini --model2 gpt-4o
#   python 1.3_async_concurrency_playground.py --mode stream --prompt "Short?" --prompt "Longer question that streams tokens..."
# -----------------------------------------------------------------------------

import os
import sys
import argparse
import asyncio
from typing import List, Tuple

from dotenv import load_dotenv, find_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig


# ---------- helpers ----------
# Rather than repeat setup code in every mode, we put it in small “factory” functions:
# hr(title) → prints a header so console output is easy to read.
# make_llm(...) → builds a model object when we need one.
# make_chain(llm) → builds the LCEL pipeline using whatever model we pass in. 

def hr(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def make_llm(model_name: str) -> ChatOpenAI:
    """Create a model with safe defaults for concurrency demos."""
    return ChatOpenAI(
        model=model_name,
        temperature=0,   # deterministic for demos
        timeout=20,
        max_retries=2,
    )


def make_chain(llm: ChatOpenAI):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are concise and factual."),
        ("human", "Question: {question}"),
    ])
    return prompt | llm | StrOutputParser()


# ---------- modes ----------

async def mode_batch(chain, config: RunnableConfig, prompts: List[str]):
    """
    A) Concurrent, ordered batch:
       - Runs many inputs concurrently (honors max_concurrency)
       - Returns results once ALL are done, order preserved
    
    # The LangChain runtime sends n independent HTTP requests to the same model endpoint.
    # Those requests are in flight at the same time (up to max_concurrency).
    # The provider's backend (a fleet of workers/GPUs) schedules each request — possibly on different machines/GPUs — and returns n independent responses.
    # When all finish, abatch gives you the results in the same order as your inputs.
    """
    hr("Mode A) batch — concurrent, ordered results")
    inputs = [{"question": q} for q in prompts]
    outs = await chain.abatch(inputs, config=config)
    for i, (q, out) in enumerate(zip(prompts, outs), start=1):
        print(f"{i}. Q: {q}\n   A: {out}\n", flush=True)


async def mode_staggered(chain, config: RunnableConfig, prompts: List[str]):
    """
    B) Staggered completion:
       - Fire multiple .ainvoke calls
       - Print each answer as soon as that task finishes. You see results as they complete (not all-at-once at the end)
    
    # ask(q) is a tiny async function that:
    # calls the LLM once (ainvoke)
    # returns a tuple (q, ans) so you know which answer belongs to which question

    # Launch:  Q1  Q2  Q3  (all scheduled right away)
    # Finish:      Q2       Q3            Q1
    # Prints:   [Q2 done] [Q3 done] [Q1 done]   ← you see them as they finish
    
    """
    hr("Mode B) staggered — print as each finishes")

    async def ask(q: str) -> Tuple[str, str]:
        ans = await chain.ainvoke({"question": q}, config=config)
        return q, ans

    tasks = [asyncio.create_task(ask(q)) for q in prompts]

    for fut in asyncio.as_completed(tasks):
        q, ans = await fut
        print(f"[done] {q}\n→ {ans}\n", flush=True)


async def mode_compare(config: RunnableConfig, prompts: List[str], model1: str, model2: str):
    """
    C) Model comparison:
       - Build two chains with different models
       - Run them in parallel for each prompt
       - Print results side-by-side

       # Defines an async function that takes your run config, a list of prompts, and two model names.
       # Builds two independent pipelines with the same prompt & parser, but different LLMs.
       # For a single question q, it fires two requests concurrently (one per model) and waits for both to finish.
       # asyncio.gather(...) returns (a1, a2) once both are done.

    """
    hr(f"Mode C) compare — {model1} vs {model2}")

    chain1 = make_chain(make_llm(model1))
    chain2 = make_chain(make_llm(model2))

    async def compare_one(q: str):
        a1, a2 = await asyncio.gather(
            chain1.ainvoke({"question": q}, config=config),
            chain2.ainvoke({"question": q}, config=config),
        )
        print(f"Q: {q}\n[{model1}] {a1}\n[{model2}] {a2}\n", flush=True)

    await asyncio.gather(*(compare_one(q) for q in prompts))


async def mode_stream(chain, config: RunnableConfig, prompts: List[str]):
    """
    D) Concurrent streaming:
       - Start multiple .astream calls
       - Tokens interleave; prefixed with a label for readability

       # start separate streaming requests for Q1, Q2, Q3 at the same time, and your terminal shows interleaved tokens because all three async tasks are printing as chunks arrive.
       # Starts N separate requests to the same chain (one per prompt).
       # Each request uses .astream(...), which yields incremental chunks of the final output.
       # Because all requests run concurrently, their chunks interleave on your terminal. We prefix each stream with a label ([A], [B], …) so you can tell them apart.
    
    
    
    
    """
    hr("Mode D) stream — concurrent token streams")

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    async def stream_one(label: str, q: str):
        print(f"[{label}] ", end="", flush=True)
        async for chunk in chain.astream({"question": q}, config=config):
            print(chunk, end="", flush=True)
        print(f"\n[{label}] (done)\n", flush=True)

    tasks = [
        asyncio.create_task(stream_one(labels[i % len(labels)], q))
        for i, q in enumerate(prompts)
    ]
    await asyncio.gather(*tasks)


# ---------- main ----------

async def amain(args):
    # env
    load_dotenv(find_dotenv())
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY (env or .env).", file=sys.stderr)
        sys.exit(1)

    # chain + config
    llm = make_llm(args.model1)  # primary model for modes A/B/D
    chain = make_chain(llm)
    config = RunnableConfig(
        tags=[f"mode:{args.mode}", "async-demo"],
        metadata={"owner": "@george", "project": "async-playground"},
        run_name=f"async_{args.mode}",
        max_concurrency=args.max_concurrency,
    )

    # choose prompts
    prompts = args.prompts or [
        "Give me a one-liner definition of LCEL.",
        "Name two benefits of streaming LLM outputs.",
        "Why does concurrency help with LLM calls?",
    ]

    # dispatch
    if args.mode == "batch":
        await mode_batch(chain, config, prompts)
    elif args.mode == "staggered":
        await mode_staggered(chain, config, prompts)
    elif args.mode == "compare":
        # compare uses model1 vs model2
        await mode_compare(config, prompts, args.model1, args.model2)
    elif args.mode == "stream":
        await mode_stream(chain, config, prompts)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


def parse_args():
    p = argparse.ArgumentParser(description="Async concurrency playground for LangChain runnables.")
    p.add_argument(
        "--mode",
        choices=["batch", "staggered", "compare", "stream"],
        default="batch",
        help="Which demo to run.",
    )
    p.add_argument(
        "--max-concurrency",
        type=int,
        default=5,
        help="Max in-flight requests for batch/fanout.",
    )
    p.add_argument(
        "--prompt",
        dest="prompts",
        action="append",
        help="Add a prompt. Repeat flag to add multiple (overrides defaults).",
    )
    p.add_argument(
        "--model1",
        default="gpt-4o-mini",
        help="Primary model (used by modes A/B/D and left side of compare).",
    )
    p.add_argument(
        "--model2",
        default="gpt-4o",
        help="Secondary model (used by compare mode).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")

