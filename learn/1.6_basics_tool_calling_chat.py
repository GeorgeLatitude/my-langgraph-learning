# 1.6_basics_tool_calling_chat.py
# ------------------------------------------------------------
# Interactive CLI Chat with Tool Calling (WeatherAPI.com)
# - Extends 1.5_basics_tool_calling.py with a chat interface
# - Maintains conversation history across multiple user inputs
# - Shows when tools are called vs direct responses
# - Demonstrates stateful conversation with tools
#
# Learning objectives:
# - How tool calling works in multi-turn conversations
# - Conversation memory and context preservation
# - When models choose to use tools vs direct knowledge
# - Interactive testing of tool triggers
#
# Setup (same as 1.5):
#   pip install -U langchain langchain-core langchain-openai python-dotenv requests pytz
#   export OPENAI_API_KEY="sk-..."
#   export WEATHERAPI_KEY="your_weatherapi_key"   # get from https://www.weatherapi.com/

## Question Types to Test

### Weather Questions (Triggers Tool)
#```
# What's the weather in London?
# Check the weather for Tokyo, Japan
# How's the weather in New York in imperial units?
# Current temperature in Paris, France
# Weather in Amsterdam right now?
#```

### General Knowledge (No Tool)
#```
# What is the capital of France?
# Tell me a joke
# What's 2+2?
# How does photosynthesis work?
# Explain quantum computing
#```

### Mixed Conversations
#```
# 1. "What's the weather in London?"
# 2. "Is it usually this warm there?"
# 3. "Tell me about London attractions"
# 4. "What's the weather like in Paris?"
#```
#
# Run:
#   cd learn
#   python 1.6_basics_tool_calling_chat.py
# ------------------------------------------------------------
# This script builds on 1.5 by adding:
# 1. Interactive chat loop (instead of single questions)
# 2. Conversation history management
# 3. Clear indicators of tool usage
# 4. Graceful exit handling
# 5. Better user experience with prompts and formatting

from __future__ import annotations
import os
import sys
import json
import time
from datetime import datetime, timezone
from typing import List, Dict, Any, Literal, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

import requests

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool


# -----------------------------
# Tiny structured logger - structured JSON logs so you can trace the agent's behavior.
# This helps us understand when and why the model decides to use tools.
# -----------------------------
def log(event: str, **kwargs):
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **kwargs}
    print("[LOG]", json.dumps(payload, ensure_ascii=False))


# -----------------------------
# Simple TTL cache for GETs
# Prevents duplicate API calls for the same weather queries within 3 minutes.
# This is important for interactive chat - users might ask the same question multiple times.
# -----------------------------
class TTLCache:
    def __init__(self, ttl_seconds: int = 300, max_items: int = 256):
        self.max_items = max_items
        self._data: Dict[Tuple, Tuple[datetime, Any]] = {}

    def get(self, key: Tuple) -> Optional[Any]:
        item = self._data.get(key)
        if not item:
            return None
        ts, value = item
        if datetime.now(timezone.utc) - ts > self.ttl:
            self._data.pop(key, None)
            return None
        return value

    def set(self, key: Tuple, value: Any):
        # simple eviction if overflowing
        if len(self._data) >= self.max_items:
            self._data.pop(next(iter(self._data)))
        self._data[key] = (datetime.now(timezone.utc), value)


_cache = TTLCache(ttl_seconds=180, max_items=128)


# ----------------------------------------------------------
# Weather tool — calls WeatherAPI current weather endpoint
# Same implementation as 1.5, but now used in interactive chat
# ----------------------------------------------------------
def _call_weatherapi(q: str, units: Literal["metric", "imperial"]) -> Dict[str, Any]:
    """
    Low-level HTTP call with retries and timeouts.
    Idempotent read; safe to retry.
    """
    api_key = os.getenv("WEATHERAPI_KEY")
    if not api_key:
        raise RuntimeError(
            "WEATHERAPI_KEY not set. Get one from https://www.weatherapi.com/ and export WEATHERAPI_KEY."
        )

    # WeatherAPI supports temp_c/temp_f in the same response, but we'll still let the model ask for units.
    params = {
        "key": api_key,
        "q": q,        # city or city,country; also supports lat,long or postal
        "aqi": "no",
    }

    url = "https://api.weatherapi.com/v1/current.json"
    timeout = (4.0, 10.0)  # (connect, read) seconds

    # Basic manual retry (3 tries, exponential backoff)
    last_err = None
    for attempt in range(1, 4):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                return _normalize_weather_response(data, units)
            # 4xx/5xx
            last_err = RuntimeError(f"WeatherAPI HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            last_err = e
        time.sleep(0.4 * attempt)
    raise last_err or RuntimeError("Unknown error calling WeatherAPI")


def _normalize_weather_response(data: Dict[str, Any], units: Literal["metric","imperial"]) -> Dict[str, Any]:
    """
    Extract only what we want the model/user to see. Keep it small, stable, and well-typed.
    """
    loc = data.get("location", {}) or {}
    cur = data.get("current", {}) or {}
    condition = (cur.get("condition") or {}).get("text")

    # Provide both c/f, wind kph/mph—then pick requested units in formatted summary.
    result = {
        "location": {
            "name": loc.get("name"),
            "region": loc.get("region"),
            "country": loc.get("country"),
            "lat": loc.get("lat"),
            "lon": loc.get("lon"),
            "tz_id": loc.get("tz_id"),
            "localtime": loc.get("localtime"),
        },
        "observed": {
            "last_updated": cur.get("last_updated"),
            "is_day": cur.get("is_day") == 1,
            "condition": condition,
            "temp_c": cur.get("temp_c"),
            "temp_f": cur.get("temp_f"),
            "feelslike_c": cur.get("feelslike_c"),
            "feelslike_f": cur.get("feelslike_f"),
            "wind_kph": cur.get("wind_kph"),
            "wind_mph": cur.get("wind_mph"),
            "wind_dir": cur.get("wind_dir"),
            "humidity": cur.get("humidity"),
            "cloud": cur.get("cloud"),
        },
        "units_pref": units,
        "source": "weatherapi.com/current",
    }
    return result


def _format_weather_brief(payload: Dict[str, Any]) -> str:
    """
    Make a short, human-friendly sentence honoring unit preference.
    """
    loc = payload["location"]
    obs = payload["observed"]
    units = payload["units_pref"]

    city = ", ".join([x for x in [loc.get("name"), loc.get("country")] if x])
    cond = obs.get("condition") or "Unknown conditions"
    if units == "imperial":
        temp = f"{obs.get('temp_f')}°F (feels {obs.get('feelslike_f')}°F)"
        wind = f"{obs.get('wind_mph')} mph {obs.get('wind_dir') or ''}".strip()
    else:
        temp = f"{obs.get('temp_c')}°C (feels {obs.get('feelslike_c')}°C)"
        wind = f"{obs.get('wind_kph')} km/h {obs.get('wind_dir') or ''}".strip()

    return f"{city}: {cond}, {temp}, wind {wind}, humidity {obs.get('humidity')}% (obs at {obs.get('last_updated')}, {loc.get('tz_id')})."


@tool
def weather_current(
    city: str,
    country: Optional[str] = None,
    units: Literal["metric", "imperial"] = "metric",
) -> Dict[str, Any]:
    """
    Get the current weather for a city (optionally include country).
    Returns a compact JSON with normalized fields and a 'brief' string.
    Idempotent, fast (cached), and retry-safe.
    """
    q = city if not country else f"{city},{country}"
    cache_key = (q.strip().lower(), units)
    cached = _cache.get(cache_key)
    if cached:
        log("tool.weather_current.cache_hit", inputs={"q": q, "units": units})
        return cached

    payload = _call_weatherapi(q=q, units=units)
    payload["brief"] = _format_weather_brief(payload)

    # Log without leaking secrets
    log("tool.weather_current", inputs={"q": q, "units": units}, output={**payload, "source": payload.get("source")})
    _cache.set(cache_key, payload)
    return payload


# ----------------------------------------------------------
# Build LLM with bound tools
# Same as 1.5, but now used in interactive chat
# ----------------------------------------------------------
def build_llm():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)
    base_llm = ChatOpenAI(model="gpt-5-nano", temperature=1)
    return base_llm.bind_tools([weather_current])


# ----------------------------------------------------------
# Interactive Chat Loop
# This is the main addition - maintains conversation history and provides interactive experience
# ----------------------------------------------------------
def run_interactive_chat():
    """
    Main interactive chat function.
    Maintains conversation history and provides a CLI interface for testing tool calling.
    """
    print("=" * 70)
    print("🤖 Interactive Weather Chat (with Tool Calling)")
    print("=" * 70)
    print("💡 Ask me about weather, or anything else! I'll use tools when needed.")
    print("💡 Type 'quit', 'exit', or 'bye' to end the conversation.")
    print("💡 Try: 'What's the weather in London?' or 'Tell me a joke'")
    print("=" * 70)

    # Initialize conversation history with system message
    # This system message is crucial - it tells the model when to use the weather tool
    system_prompt = (
        "You are a helpful assistant and will ALWAYS retrieve the latest weather via the weather_current tool "
        "whenever the user asks about weather. Pass the city (and country if provided). "
        "After receiving the tool result, summarize briefly using the 'brief' field. "
        "For non-weather questions, just respond normally using your knowledge."
    )

    messages = [{"role": "system", "content": system_prompt}]
    llm = build_llm()

    # Configuration for tracing and debugging
    config = RunnableConfig(
        tags=["demo", "tool-calling", "interactive-chat"],
        metadata={"project": "lcel101-tools", "owner": "@george"},
        run_name="interactive_weather_chat",
    )

    turn_number = 1

    # Main interactive loop
    while True:
        try:
            # Get user input with a clear prompt
            user_input = input(f"\n[Turn {turn_number}] You: ").strip()

            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                print("👋 Goodbye! Thanks for chatting.")
                break

            # Skip empty inputs
            if not user_input:
                continue

            # Add user message to conversation history
            messages.append({"role": "user", "content": user_input})

            print(f"\n🤔 Thinking... (Turn {turn_number})")

            # Track timing for performance insights
            start_time = time.time()

            # Process through the tool loop (max 4 steps to prevent infinite loops)
            step = 1
            while step <= 4:
                log("chat.step.start", turn=turn_number, step=step)

                # Get AI response
                ai: AIMessage = llm.invoke(messages, config=config)

                # Check if this is a final response or needs tool calls
                if isinstance(ai, dict) and "tool_calls" in ai:
                    print(f"🔧 Tool calls detected (step {step}):")
                    for tc in ai["tool_calls"]:
                        name = tc["name"]
                        args = tc.get("args", {}) or {}
                        print(f"   • Calling {name} with {args}")

                    # Execute the tool calls
                    for tc in ai["tool_calls"]:
                        name = tc["name"]
                        args = tc.get("args", {}) or {}

                        tool_fn = {"weather_current": weather_current}.get(name)
                        try:
                            tool_result = tool_fn.invoke(args) if tool_fn else f"[Tool {name} not found]"
                        except Exception as e:
                            tool_result = {"error": str(e)}

                        # Add tool response to conversation
                        # Create tool message in the exact format OpenAI expects
                        tool_message_dict = {
                            "role": "tool",
                            "content": json.dumps(tool_result, ensure_ascii=False),
                            "tool_call_id": tc["id"]
                        }
                        messages.append(tool_message_dict)
                        print(f"   ✓ {name} completed")

                    step += 1
                    continue

                # No more tool calls - this is the final answer
                final_text = ai.get("content", "") if isinstance(ai, dict) else (ai.content if isinstance(ai.content, str) else str(ai.content))

                # Calculate response time
                response_time_ms = int((time.time() - start_time) * 1000)

                print(f"\n🤖 Assistant: {final_text}")
                print(f"⏱️  Response time: {response_time_ms}ms")

                # Log the final response
                log("chat.final_response", turn=turn_number, response_time_ms=response_time_ms, used_tools=(step > 1))

                break

            # Safety check - if we hit max steps, something went wrong
            if step > 4:
                print("⚠️  Max steps reached - the model might be stuck in a loop.")

            turn_number += 1

        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("💡 Try again or type 'quit' to exit.")


# ----------------------------------------------------------
# Demo function (for testing without interactive mode)
# ----------------------------------------------------------
def run_demo():
    """Non-interactive demo for testing the chat system."""
    print("Running non-interactive demo...")

    system_prompt = (
        "You are a helpful assistant and will ALWAYS retrieve the latest weather via the weather_current tool "
        "whenever the user asks about weather. Pass the city (and country if provided). "
        "After receiving the tool result, summarize briefly using the 'brief' field."
    )

    # Test different types of questions to see tool usage patterns
    test_questions = [
        "What's the weather like in Tokyo?",  # Should trigger tool
        "Tell me about the capital of France.",  # Should NOT trigger tool
        "How's the weather in London right now?",  # Should trigger tool
        "What's 2+2?",  # Should NOT trigger tool
        "Check the weather for Paris, France in metric units.",  # Should trigger tool
    ]

    messages = [SystemMessage(content=system_prompt)]
    llm = build_llm()

    for i, question in enumerate(test_questions, 1):
        print(f"\n--- Test {i}: {question} ---")

        # Add user message
        messages.append(HumanMessage(content=question))

        # Simple tool loop (not as robust as the interactive version)
        step = 1
        while step <= 3:
            ai: AIMessage = llm.invoke(messages)

            if ai.tool_calls:
                print(f"  🔧 Using tool: {ai.tool_calls[0]['name']}")
                for tc in ai.tool_calls:
                    tool_fn = {"weather_current": weather_current}.get(tc["name"])
                    tool_result = tool_fn.invoke(tc.get("args", {}))
                    tool_message_dict = {
                        "role": "tool",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                        "tool_call_id": tc["id"]
                    }
                    messages.append(tool_message_dict)
                step += 1
                continue

            # Final answer
            final_text = ai.content if isinstance(ai.content, str) else str(ai.content)
            print(f"  🤖 Answer: {final_text}")
            break

        # Reset messages for next test (keep only system message)
        messages = [SystemMessage(content=system_prompt)]


# ----------------------------------------------------------
# Main entry point
# ----------------------------------------------------------
def main():
    """Main function - choose between interactive chat or demo mode."""
    print("🌤️  LangGraph Learning: Interactive Tool Calling Chat")
    print("=" * 60)

    # Check if we want demo mode (run with --demo flag)
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo()
    else:
        # Default to interactive mode
        run_interactive_chat()


if __name__ == "__main__":
    main()
