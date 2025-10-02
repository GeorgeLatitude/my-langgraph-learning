# 1.6_basics_tool_calling_chat_demo.py
# ------------------------------------------------------------
# Demo script showing different question types and when tools are triggered
# This helps you understand the patterns of tool calling behavior
# ------------------------------------------------------------
# Run this to see examples of:
# - Weather questions (triggers tool)
# - General knowledge questions (no tool)
# - Mixed conversations
# - Tool usage patterns

import sys
import os

# Add the learn directory to path so we can import from 1.6_basics_tool_calling_chat
sys.path.insert(0, os.path.dirname(__file__))

def demo_question_types():
    """Demonstrate different types of questions and tool usage patterns."""

    print("🌤️  Tool Calling Demo - Question Types and Tool Usage")
    print("=" * 60)

    print("\n1. WEATHER QUESTIONS (triggers tool):")
    print("   • 'What's the weather in London?'")
    print("   • 'Check weather for Tokyo, Japan'")
    print("   • 'How's the weather in New York in imperial units?'")
    print("   • 'Current temperature in Paris, France'")

    print("\n2. GENERAL KNOWLEDGE (no tool needed):")
    print("   • 'What is the capital of France?'")
    print("   • 'How does photosynthesis work?'")
    print("   • 'Tell me a joke'")
    print("   • 'What's 2+2?'")
    print("   • 'Explain quantum computing'")

    print("\n3. MIXED CONVERSATIONS:")
    print("   • Weather questions followed by follow-ups")
    print("   • Asking about weather then asking related questions")
    print("   • Context-dependent responses")

    print("\n4. WHAT TO OBSERVE:")
    print("   • 🔧 Tool calls show when the model uses external data")
    print("   • 🤖 Direct responses show when model uses its training data")
    print("   • 💬 Conversation history affects responses")
    print("   • 🏷️  System prompt guides tool usage")

    print("\n5. TESTING TIPS:")
    print("   • Try weather questions with/without country codes")
    print("   • Ask the same question twice (should use cache)")
    print("   • Mix weather and non-weather questions")
    print("   • See how context carries over between turns")

if __name__ == "__main__":
    demo_question_types()
