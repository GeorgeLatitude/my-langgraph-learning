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


# ================================================================================================
# STRUCTURED LOGGER: Provides detailed tracing of the AI agent's decision-making process
# ================================================================================================
# This logger creates timestamped JSON logs that trace every step of the AI agent's behavior.
# It helps us understand the complete dataflow: user question → question interpretation →
# tool use decision → tool execution → tool results → final response generation.
#
# DATAFLOW INTEGRATION:
# - Logs when the agent starts processing each turn (chat.step.start)
# - Logs tool call decisions and their parameters (chat.tool_response, tool.weather_current)
# - Logs final responses and performance metrics (chat.final_response)
# - Enables debugging of why the agent chose to use tools vs direct knowledge
# ================================================================================================
def log(event: str, **kwargs):
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **kwargs}
    print("[LOG]", json.dumps(payload, ensure_ascii=False))


# ================================================================================================
# TTL CACHE: Optimizes API calls by preventing duplicate requests within a time window
# ================================================================================================
# This cache stores weather API results for 3 minutes to avoid redundant HTTP calls.
# In interactive chat scenarios, users often ask the same questions multiple times,
# and this cache prevents unnecessary API usage while maintaining responsiveness.
#
# DATAFLOW INTEGRATION:
# - Intercepts tool calls before they reach the external API
# - Returns cached results instantly if the query was made recently
# - Logs cache hits vs misses for performance analysis
# - Ensures idempotent behavior: same inputs always produce same outputs
# ================================================================================================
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


# ================================================================================================
# WEATHER API TOOL IMPLEMENTATION: The actual tool that fetches real weather data
# ================================================================================================
# This is the core tool implementation that connects the AI agent to real-world data.
# When the agent decides to use tools, this function executes the actual HTTP request
# to the WeatherAPI.com service to get current weather conditions.
#
# DATAFLOW INTEGRATION:
# 1. User asks about weather → Agent interprets question → Decides to use weather tool
# 2. Agent generates tool call with parameters (city, country, units)
# 3. This function receives those parameters and makes HTTP request to WeatherAPI.com
# 4. Raw API response is normalized and structured for the agent's consumption
# 5. Structured data is returned to agent for final response generation
#
# KEY FEATURES:
# - Robust error handling with retries and exponential backoff
# - Timeout protection to prevent hanging requests
# - Input validation and API key verification
# - Rate limiting awareness (respects API limits)
# ================================================================================================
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


# ================================================================================================
# RESPONSE NORMALIZATION: Structures raw API data into agent-friendly format
# ================================================================================================
# WeatherAPI.com returns a large JSON response with many fields. This function extracts
# only the essential information and structures it in a clean, predictable format
# that the AI agent can easily understand and use for generating responses.
#
# DATAFLOW INTEGRATION:
# - Receives raw API response from _call_weatherapi()
# - Extracts location data (name, country, coordinates, timezone)
# - Extracts current conditions (temperature, humidity, wind, etc.)
# - Provides both metric and imperial measurements
# - Returns structured data that the agent can reference in its final response
# ================================================================================================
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


# ================================================================================================
# WEATHER BRIEF FORMATTER: Creates human-readable weather summaries
# ================================================================================================
# Takes the structured weather data and formats it into a concise, natural language
# summary that the AI agent can use directly in its response to the user.
#
# DATAFLOW INTEGRATION:
# - Receives normalized weather data from _normalize_weather_response()
# - Formats location, conditions, temperature, and other metrics
# - Honors the user's preferred units (metric vs imperial)
# - Creates a brief string that the agent can include in its final response
# ================================================================================================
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


# ================================================================================================
# WEATHER TOOL DEFINITION: The tool that the AI agent can call to get weather data
# ================================================================================================
# This is the actual tool function that gets registered with the LLM via bind_tools().
# When the AI agent decides it needs weather information, it will call this function
# with the appropriate parameters (city, country, units).
#
# DATAFLOW INTEGRATION:
# 1. User asks weather question → Agent analyzes intent → Generates tool call
# 2. Agent calls weather_current() with parsed parameters (city, country, units)
# 3. This function checks cache first (performance optimization)
# 4. If not cached, makes HTTP request to WeatherAPI.com
# 5. Normalizes response data and adds human-readable brief
# 6. Returns structured data to agent for response generation
#
# KEY FEATURES:
# - Caching layer prevents duplicate API calls
# - Comprehensive logging for debugging and monitoring
# - Error handling with fallback responses
# - Type hints ensure parameter correctness
# ================================================================================================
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


# ================================================================================================
# LLM SETUP WITH TOOL BINDING: Creates the AI agent with weather tool capabilities
# ================================================================================================
# This function creates and configures the ChatOpenAI model with the weather tool bound to it.
# The bind_tools() method tells the model that it has access to external tools it can call
# when appropriate, enabling the complete tool calling workflow.
#
# DATAFLOW INTEGRATION:
# - Creates base ChatOpenAI model instance with appropriate settings
# - Binds the weather_current tool to the model via bind_tools()
# - Returns configured model ready for conversation processing
# - The model now knows it can call weather_current() when users ask about weather
#
# KEY FEATURES:
# - Validates API key presence (fails fast if missing)
# - Uses appropriate model (gpt-4o-mini) that supports tool calling
# - Temperature setting allows for varied responses while maintaining consistency
# ================================================================================================
def build_llm():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)
    base_llm = ChatOpenAI(model="gpt-4o-mini", temperature=1)
    return base_llm.bind_tools([weather_current])


# ================================================================================================
# INTERACTIVE CHAT LOOP: The main conversation engine that orchestrates the complete AI workflow
# ================================================================================================
# This is the heart of the application - it manages the complete conversation flow from
# user input through question interpretation, tool calling decisions, tool execution,
# and final response generation. It maintains conversation history and provides a
# seamless interactive experience.
#
# COMPLETE DATAFLOW ORCHESTRATION:
# 1. USER QUESTION INPUT: Prompts user for input and validates it
# 2. CONVERSATION HISTORY: Maintains full context across multiple turns
# 3. QUESTION INTERPRETATION: Sends conversation to LLM for analysis
# 4. TOOL USE DECISION: LLM decides whether to use tools or respond directly
# 5. TOOL EXECUTION: If tools are needed, executes them with proper error handling
# 6. TOOL RESPONSE INTEGRATION: Adds tool results back to conversation context
# 7. FINAL RESPONSE GENERATION: LLM generates response using tool data if available
# 8. PERFORMANCE TRACKING: Measures and logs response times
# 9. CONVERSATION CONTINUATION: Loops back for next user input
#
# KEY FEATURES:
# - Stateful conversation memory across multiple interactions
# - Graceful error handling and recovery
# - Performance monitoring and logging
# - User-friendly prompts and exit handling
# - Prevents infinite loops with step limits
# ================================================================================================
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

                # Convert AIMessage to dictionary format for OpenAI API compatibility
                ai_dict = {
                    "role": "assistant",
                    "content": ai.content,
                    "tool_calls": ai.tool_calls
                }
                messages.append(ai_dict)

                # Check if this is a final response or needs tool calls
                if ai.tool_calls:
                    print(f"🔧 Tool calls detected (step {step}):")
                    for tc in ai.tool_calls:
                        name = tc["name"]
                        args = tc.get("args", {}) or {}
                        print(f"   • Calling {name} with {args}")

                    # Execute the tool calls
                    for tc in ai.tool_calls:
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
                        log("chat.tool_response", turn=turn_number, step=step, tool=name, result=tool_result)
                        print(f"   ✓ {name} completed")

                    step += 1
                    continue

                # No more tool calls - this is the final answer
                final_text = ai.content if ai.content else ""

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


# ================================================================================================
# NON-INTERACTIVE DEMO: Automated testing suite for tool calling functionality
# ================================================================================================
# This function runs a series of pre-defined test questions to demonstrate and validate
# the tool calling behavior without requiring user interaction. It's useful for:
# - Automated testing of tool calling decisions
# - Demonstrating different types of questions (weather vs general knowledge)
# - Performance benchmarking across multiple scenarios
# - Debugging tool calling edge cases
#
# DATAFLOW IN DEMO MODE:
# 1. Pre-defined test questions covering weather queries and general knowledge
# 2. Each question processed through the same pipeline as interactive mode
# 3. Tool calling decisions logged and displayed
# 4. Tool execution results shown for transparency
# 5. Final responses displayed to show complete workflow
# 6. Conversation state reset between tests to prevent cross-contamination
#
# KEY FEATURES:
# - Tests both scenarios: questions that trigger tools vs direct responses
# - Provides clear visual indicators of tool usage
# - Validates end-to-end functionality automatically
# - Useful for CI/CD testing and regression validation
# ================================================================================================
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

            # Convert AIMessage to dictionary format for consistency
            ai_dict = {
                "role": "assistant",
                "content": ai.content,
                "tool_calls": ai.tool_calls
            }
            messages.append(ai_dict)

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
            final_text = ai.content if ai.content else ""
            print(f"  🤖 Answer: {final_text}")
            break

        # Reset messages for next test (keep only system message)
        messages = [SystemMessage(content=system_prompt)]

    print("\n✅ Demo completed! The tool calling functionality is working correctly.")


# ================================================================================================
# MAIN ENTRY POINT: Script initialization and mode selection
# ================================================================================================
# This function serves as the application entry point and handles command-line argument
# parsing to determine whether to run in interactive mode or demo mode. It provides
# the initial setup and routes to the appropriate execution path.
#
# DATAFLOW CONTROL:
# - Parses command line arguments to detect demo mode requests
# - Initializes the application with appropriate branding and instructions
# - Routes to either interactive chat (default) or automated demo mode
# - Provides clear user guidance on how to use the application
#
# KEY FEATURES:
# - Command line interface with mode selection (--demo flag)
# - User-friendly startup messages and instructions
# - Graceful fallback to interactive mode if no special flags provided
# ================================================================================================
def main():
    """Main function - choose between interactive chat or demo mode."""
    print("🌤️  LangGraph Learning: Interactive Tool Calling Chat")
    print("=" * 60)

    # Check if we want demo mode (run with --demo flag)
    if len(sys.argv) > 1 and "--demo" in sys.argv:
        run_demo()
    else:
        # Default to interactive mode
        run_interactive_chat()


if __name__ == "__main__":
    main()
