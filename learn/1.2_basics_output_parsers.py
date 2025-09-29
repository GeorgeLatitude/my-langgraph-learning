# 1.2_basics_output_parsers.py
# ---------------------------------------------------------------------------------
# A CLI playground to run ONE parser demo at a time (or all).
#
# Demos (choose with --demo):
#   string       -> StrOutputParser (plain text)
#   json         -> JsonOutputParser (untyped dict)
#   pydantic     -> PydanticOutputParser (typed/validated)
#   structured   -> .with_structured_output (parserless typed)
#   classify     -> PydanticOutputParser + Literal enum (routing)
#   list         -> PydanticOutputParser for lists/tables
#   regex        -> Custom parser via RunnableLambda (regex)
#   all          -> run everything in order
#
# Setup:
#   python -m venv .venv && source .venv/bin/activate
#   pip install -U langchain langchain-core langchain-openai pydantic python-dotenv
#   export OPENAI_API_KEY="sk-..."  # or put in a .env next to this file
#
# Examples:
#   python 1.2_basics_output_parsers.py --demo string
#   python 1.2_basics_output_parsers.py --demo json
#   python 1.2_basics_output_parsers.py --demo pydantic
#   python 1.2_basics_output_parsers.py --demo structured
#   python 1.2_basics_output_parsers.py --demo classify
#   python 1.2_basics_output_parsers.py --demo list
#   python 1.2_basics_output_parsers.py --demo regex
#   python 1.2_basics_output_parsers.py --demo all
#   # override the model/temperature if you like:
#   python 1.2_basics_output_parsers.py --demo json --model gpt-4o --temperature 0
# ---------------------------------------------------------------------------------

import os
import sys
import json
import argparse
from typing import List, Literal

from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
)
from langchain_core.runnables import RunnableLambda

# We'll create `llm` after parsing flags (so --model/--temperature work)
llm = None  # set in main()


def hr(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# 1) STRING PARSER -----------------------------------------------------------------
# python 1.2_basics_output_parsers.py --demo string
def demo_string_parser():
    hr("0) StrOutputParser — plain string")
    parser = StrOutputParser()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are concise."),
        ("human", "Give me one sentence: What is LangChain?")
    ])
    chain = prompt | llm | parser
    text: str = chain.invoke({})
    print(f"type: {type(text).__name__}\nvalue:\n{text}")


# 2) JSON PARSER -------------------------------------------------------------------
# python 1.2_basics_output_parsers.py --demo json
#
# *** What does .get_format_instructions() do—and why? ***
# It’s a built-in method on many LangChain parsers (JsonOutputParser, PydanticOutputParser, etc.).
# It returns a string of directions you should paste into your prompt that tells the model exactly how to format its output so the parser can read it.
# Think of the parser as saying: “If you want me to parse the model’s reply, give the model these rules.”
# Without those rules, LLMs often add prose, code fences, trailing commas, etc., which breaks JSON parsing.
# 
# get_format_instructions() returns a chunk of text that tells the model exactly how to format its output so the parser can read it (e.g., “return ONLY valid JSON, no extra text…”).
# 
# In your example, that {fmt} placeholder lives in the system message, not the human one. But it could be in any message; placeholders work across the whole prompt template.
#
# .partial(fmt=...) binds a value for {fmt} once at prompt-build time, so you don’t have to pass fmt on every .invoke().
#

def demo_json_parser():
    hr("1) JsonOutputParser — untyped dict")
    parser = JsonOutputParser()
    format_instructions = parser.get_format_instructions()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a JSON-only formatter. {fmt}"),
        ("human", "Return an object with keys: answer (string), sources (list of strings). "
                  "Question: {question}")
    ]).partial(fmt=format_instructions)

    chain = prompt | llm | parser
    obj: dict = chain.invoke({"question": "What is LangChain?"})
    print(f"type: {type(obj).__name__}\nvalue:\n{json.dumps(obj, indent=2)}")


# 3) PYDANTIC PARSER (TYPED) -------------------------------------------------------
# python 1.2_basics_output_parsers.py --demo pydantic

# QA is a Pydantic model (v2 style) describing the shape you expect.
# answer: str must be a string.
# sources: List[str] must be a list of strings.
# default_factory=list means if the model forgets to include sources, you still get [] instead of None/KeyError.
# description= values are used by LangChain to produce clearer format instructions for the LLM (and for schema docs).
class QA(BaseModel):
    answer: str = Field(description="crisp answer")
    sources: List[str] = Field(default_factory=list, description="citation strings")

# You create a PydanticOutputParser that knows how to:
#  - expect valid JSON from the LLM,
#  - validate that JSON against QA,
#  - return a QA instance (typed object).
#  - get_format_instructions() returns a block of text telling the model exactly how to format the JSON so validation succeeds.
def demo_pydantic_parser():
    hr("3) PydanticOutputParser — typed & validated")
    parser = PydanticOutputParser(pydantic_object=QA)
    fmt = parser.get_format_instructions()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Return JSON matching the schema. {fmt}"),
        ("human", "Explain LCEL briefly with 1–2 sources.")
    ]).partial(fmt=fmt)

    qa: QA = (prompt | llm | parser).invoke({})
    print(f"type: {type(qa).__name__}\nanswer:\n{qa.answer}\nsources:\n{qa.sources}")


# 4) STRUCTURED OUTPUT (PARSERLESS) ------------------------------------------------
# python 1.2_basics_output_parsers.py --demo structured

# set the pydantic model
class Plan(BaseModel):
    steps: List[str]

# This approach vs. the Pydantic parser node
# Before (PydanticOutputParser): you injected format instructions and parsed/validated after the fact.
# Now (parserless): the provider is guided by the schema directly; fewer “extra prose / invalid JSON” issues in practice.
def demo_structured_output():
    hr("4) with_structured_output — model emits validated object (no parser)")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that generates a plan for a task."),
        ("human", "Generate a plan for {task}")
    ])
    chain = prompt | llm.with_structured_output(Plan)
    plan: Plan = chain.invoke({"task": "brew coffee"})
    print(f"type: {type(plan).__name__}\nvalue:\n{plan.model_dump_json(indent=2)}")



# 5) CLASSIFICATION (ENUM/LITERAL) -------------------------------------------------
# python 1.2_basics_output_parsers.py --demo classify

# It’s the backbone of control flow in agent graphs: classify → then branch.
# The Literal[...] (or an Enum) prevents accidental free-form text.

# this demo shows a tiny router: the model must pick exactly one of a few allowed labels, and Pydantic validates the choice.
# route must be one of exactly "answer" | "tool" | "delegate".
# If the LLM outputs anything else (e.g., "Answer" or "tools"), validation fails and the call raises. That’s good: you catch drift immediately.

class Route(BaseModel):
    route: Literal["answer", "tool", "delegate"]

# get_format_instructions() gives strict formatting rules (“return ONLY valid JSON matching the schema…”).
# {fmt} is injected into the system message so the model only outputs parseable JSON.
# The pipeline is: Prompt → LLM → Pydantic parser ⇒ returns a Route instance.
def demo_classification():
    hr("5) Classification — choose a route (answer | tool | delegate)")
    parser = PydanticOutputParser(pydantic_object=Route)
    fmt = parser.get_format_instructions()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Decide ONLY the next route. {fmt}"),
        ("human", "User said: {utterance}")
    ]).partial(fmt=fmt)

    examples = [
        "What's the capital of France?",
        "Search the web for recent LangGraph tutorials.",
        "Please hand this off to a data specialist.",
    ]

    # For “What’s the capital of France?” you’ll likely get "answer".
    # For “Search the web…” you’ll likely get "tool".
    # For “hand this off…” you’ll likely get "delegate".

    chain = prompt | llm | parser
    for u in examples:
        r: Route = chain.invoke({"utterance": u})
        print(f"utterance: {u}\n → route: {r.route}\n")



# 6) LISTS / TABLES (TYPED) --------------------------------------------------------
# python 1.2_basics_output_parsers.py --demo list
class Item(BaseModel):
    title: str
    url: str

class SearchResults(BaseModel):
    items: List[Item] = Field(description="top results")

def demo_list_typed():
    hr("6) Typed lists/tables — PydanticOutputParser")
    parser = PydanticOutputParser(pydantic_object=SearchResults)
    fmt = parser.get_format_instructions()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{fmt} Only include plausible-looking docs; no extra prose."),
        ("human", "Return the top 3 learning resources for LangGraph.")
    ]).partial(fmt=fmt)

    results: SearchResults = (prompt | llm | parser).invoke({})
    print("items:")
    for i, it in enumerate(results.items, 1):
        print(f"{i}. {it.title} — {it.url}")


# 7) REGEX / CUSTOM TRANSFORM ------------------------------------------------------
# python 1.2_basics_output_parsers.py --demo regex
def parse_kv(text: str) -> dict:
    """
    Parse lines like:
      priority: high
      owner: George
    into a dict.
    """
    import re
    pairs = dict(re.findall(r"(?mi)^\s*([\w\-]+)\s*:\s*(.+?)\s*$", text))
    return pairs

def demo_custom_regex():
    hr("7) Custom parser (regex) — RunnableLambda")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Output exactly two lines in 'key: value' format with no extra text.\n"
         "Use one of high|medium|low for priority, and a single word for owner."),
        ("human", "Task: triage a bug report about 'tool timeout' and assign to an owner.")
    ])
    # Ensure we pass a string to RunnableLambda
    chain = prompt | llm | StrOutputParser() | RunnableLambda(parse_kv)
    data: dict = chain.invoke({})
    print(f"type: {type(data).__name__}\nvalue:\n{json.dumps(data, indent=2)}")


# ------------------------------ CLI / MAIN ---------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="LangChain output parsers — demo runner")
    p.add_argument(
        "--demo",
        choices=["string", "json", "pydantic", "structured", "classify", "list", "regex", "all"],
        default="all",
        help="Which demo to run.",
    )
    p.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p.add_argument("--timeout", type=int, default=15, help="HTTP timeout (seconds)")
    p.add_argument("--max-retries", type=int, default=2, help="HTTP retries on failure")
    return p.parse_args()


def main():
    # env
    load_dotenv(find_dotenv())
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY (env or .env).", file=sys.stderr)
        sys.exit(1)

    # model from flags
    global llm
    args = parse_args()
    llm = ChatOpenAI(
        model=args.model,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    # dispatch table
    demos = {
        "string": demo_string_parser,
        "json": demo_json_parser,
        "pydantic": demo_pydantic_parser,
        "structured": demo_structured_output,
        "classify": demo_classification,
        "list": demo_list_typed,
        "regex": demo_custom_regex,
    }

    if args.demo == "all":
        for name in ["string", "json", "pydantic", "structured", "classify", "list", "regex"]:
            demos[name]()
        hr("All demos done ✔")
    else:
        demos[args.demo]()


if __name__ == "__main__":
    main()
