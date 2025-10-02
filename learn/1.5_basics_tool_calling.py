# 1.5_basics_tool_calling_weather.py
# ------------------------------------------------------------
# Tool / Function Calling with a REAL HTTP tool (WeatherAPI.com)
# - Define an idempotent weather tool that calls the HTTP API
# - Bind it to an OpenAI chat model via llm.bind_tools([...])
# - Run a "tool loop": model requests tool → we execute → append ToolMessage → continue
# - Robustness: env config, timeouts, retries, caching, clear logging
#
# Setup:
#   pip install -U langchain langchain-core langchain-openai python-dotenv requests pytz
#   export OPENAI_API_KEY="sk-..."
#   export WEATHERAPI_KEY="your_weatherapi_key"   # get from https://www.weatherapi.com/
#
# Run:
#   cd learn
#   python 1.5_basics_tool_calling.py
# ------------------------------------------------------------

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
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool


# -----------------------------
# Tiny structured logger - structured JSON logs so you can trace the agent’s behavior.
# -----------------------------
def log(event: str, **kwargs):
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **kwargs}
    print("[LOG]", json.dumps(payload, ensure_ascii=False))


# -----------------------------
# Simple TTL cache for GETs
# -----------------------------
#
# Stores tool outputs keyed by (query, units) for 3 minutes.
# Idempotent tool design principle: if you retry or re-ask, you don’t incur extra HTTP calls.
# You see it used inside weather_current (cache before/after the HTTP call).
class TTLCache:
    def __init__(self, ttl_seconds: int = 300, max_items: int = 256):
        self.max_items = max_items
        self._data: Dict[Tuple, Tuple[datetime, Any]] = {}

    def get(self, key: Tuple) -> Optional[Any]:
        item = self._data.get(key)
        if not item:
            return None
        ts, value = item
        if datetime.utcnow() - ts > self.ttl:
            self._data.pop(key, None)
            return None
        return value

    def set(self, key: Tuple, value: Any):
        # simple eviction if overflowing
        if len(self._data) >= self.max_items:
            self._data.pop(next(iter(self._data)))
        self._data[key] = (datetime.utcnow(), value)


_cache = TTLCache(ttl_seconds=180, max_items=128)


# ----------------------------------------------------------
# Weather tool — calls WeatherAPI current weather endpoint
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
# ----------------------------------------------------------
def build_llm():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set OPENAI_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)
    base_llm = ChatOpenAI(model="gpt-5-nano", temperature=1)
    return base_llm.bind_tools([weather_current])


# ----------------------------------------------------------
# Tool loop
# ----------------------------------------------------------
def run_with_tools(system_prompt: str, user_input: str, max_steps: int = 4) -> str:
    llm = build_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]
    config = RunnableConfig(
        tags=["demo", "tool-calling", "weather"],
        metadata={"project": "lcel101-tools", "owner": "@george"},
        run_name="tool_calling_weather_demo",
    )

    for step in range(1, max_steps + 1):
        log("loop.step.start", step=step)
        ai: AIMessage = llm.invoke(messages, config=config)
        messages.append(ai)

        if ai.tool_calls:
            for tc in ai.tool_calls:
                name = tc["name"]
                args = tc.get("args", {}) or {}
                log("loop.tool_request", step=step, tool=name, args=args)

                tool_fn = {"weather_current": weather_current}.get(name)
                try:
                    tool_result = tool_fn.invoke(args) if tool_fn else f"[Tool {name} not found]"
                except Exception as e:
                    tool_result = {"error": str(e)}

                messages.append(ToolMessage(content=json.dumps(tool_result, ensure_ascii=False), tool_call_id=tc["id"]))
                log("loop.tool_response", step=step, tool=name, result=tool_result)
            continue

        # Final answer (no more tool calls)
        final_text = ai.content if isinstance(ai.content, str) else str(ai.content)
        log("loop.final", step=step, final=final_text[:200])
        return final_text

    return "[Stopped after max_steps without a final answer.]"


# ----------------------------------------------------------
# Demo prompts — should trigger the weather tool
# ----------------------------------------------------------
def main():
    # This mirrors your n8n system msg: always route weather queries through the tool
    system_prompt = (
        "You are a helpful assistant and will ALWAYS retrieve the latest weather via the weather_current tool "
        "whenever the user asks about weather. Pass the city (and country if provided). "
        "After receiving the tool result, summarize briefly using the 'brief' field."
    )

    tests = [
        "What's the weather in Amsterdam right now?",
        "Weather in London, UK (use metric).",
        "Can you check the weather for Boston in imperial units?",
        "I'm traveling to Tokyo—what's it like outside at the moment?",
    ]

    for i, q in enumerate(tests, 1):
        print("\n" + "=" * 70)
        print(f"Q{i}: {q}")
        start = time.time()
        answer = run_with_tools(system_prompt, q)
        dur_ms = int((time.time() - start) * 1000)
        print(f"A{i}: {answer}\n(took {dur_ms} ms)")

    # Optional: a simple direct chain still works when no loop is required
    print("\n" + "=" * 70)
    print("# Bonus: LCEL chain with bound weather tool (no manual loop)")
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "Weather in Paris today?")]
    )
    llm_with_tools = build_llm()
    out = (prompt | llm_with_tools).invoke({})
    # 'out' may still be an AIMessage that asks for tools; using the loop is more instructive.
    print(out)


if __name__ == "__main__":
    main()

    