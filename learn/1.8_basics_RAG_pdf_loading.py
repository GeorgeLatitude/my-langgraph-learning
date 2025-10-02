# 1.8_RAG_pdf_loading.py
# ------------------------------------------------------------
# Document-Aware RAG Chatbot: Loading & Querying Markdown Documents
# - Loads all markdown files from RAG_documents/md_output/
# - Creates a context-aware chatbot that can answer questions about loaded documents
# - Demonstrates basic RAG (Retrieval-Augmented Generation) concepts
# - Interactive CLI for document-based conversations
#
# Learning objectives:
# - Document loading and context creation for RAG systems
# - Building document-aware chatbots with large context windows
# - Understanding context management and document chunking concepts
# - CLI interfaces for document Q&A (foundational RAG pattern)
# - How RAG combines document knowledge with LLM capabilities
# - Context length management for large documents
#
# RAG Concepts Demonstrated:
# - Document Ingestion: Loading and preprocessing document content
# - Context Creation: Combining multiple documents into chatbot knowledge
# - Retrieval: Using document content as context for LLM responses
# - Generation: LLM generates answers based on document context
#
# Setup:
#   pip install -U langchain langchain-core langchain-openai python-dotenv
#   export OPENAI_API_KEY="sk-..."
#
# Run:
#   cd learn
#   python 1.8_basics_RAG_pdf_loading.py
#
# Example Questions to Ask:
# - "What is ING's strategy for 2024?"
# - "Summarize the financial performance"
# - "What are the key risk factors mentioned?"
# - "Who are the members of the Executive Board?"
# - "What sustainability initiatives are discussed?"
# ------------------------------------------------------------

from typing import List, Dict, Optional
import os
import sys
import glob
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import asyncio

load_dotenv()

# Core RAG Concept 1: Document Ingestion
# =====================================
# In RAG systems, the first step is loading and preprocessing documents.
# This involves reading files, cleaning content, and preparing them for LLM consumption.

# Core RAG Concept 2: Context Creation
# ===================================
# After loading documents, we need to create a "context" that the LLM can use.
# This context serves as the "retrieved" information that augments the LLM's knowledge.

# Core RAG Concept 3: Context Management
# ====================================
# Large documents need careful context management. We need to balance:
# - Providing enough context for accurate answers
# - Staying within model context limits
# - Ensuring relevant information is prioritized

def load_markdown_documents(md_output_dir: str = "RAG_documents/md_output") -> str:
    """
    Load and combine all markdown documents from the specified directory.

    This function demonstrates the "Document Ingestion" phase of RAG:
    1. Discover all markdown files in the output directory
    2. Read and combine their content
    3. Create a single context string for the chatbot

    Args:
        md_output_dir: Directory containing markdown files to load

    Returns:
        Combined content from all markdown files as a single string
    """
    print("🔄 LOADING DOCUMENTS FOR RAG CHATBOT")
    print("=" * 50)

    # Step 1: Find all markdown files
    # ================================
    # In a real RAG system, this might involve:
    # - Scanning directories recursively
    # - Filtering by file type, size, or metadata
    # - Handling different document formats (PDF, DOCX, etc.)
    md_dir = Path(md_output_dir)

    if not md_dir.exists():
        print(f"❌ Error: Directory '{md_output_dir}' not found.")
        print("Make sure you've run 1.7_RAG_pdf_to_md.py first to generate markdown files.")
        return ""

    # Find all .md files (including cleaned versions)
    md_files = list(md_dir.glob("*.md"))
    print(f"📁 Found {len(md_files)} markdown files:")

    for file_path in md_files:
        print(f"   • {file_path.name}")

    if not md_files:
        print(f"❌ No markdown files found in '{md_output_dir}'")
        print("Please run the PDF to markdown conversion script first.")
        return ""

    # Step 2: Load and combine content
    # ===============================
    # This simulates the "Document Processing" step in RAG pipelines
    combined_content = []
    total_chars = 0

    for file_path in md_files:
        try:
            print(f"📖 Loading: {file_path.name}")
            content = file_path.read_text(encoding='utf-8')

            # Add document metadata (like document name)
            # This helps the LLM understand which document information comes from
            doc_header = f"\n{'='*80}\nDOCUMENT: {file_path.stem}\n{'='*80}\n"
            combined_content.append(doc_header + content)

            total_chars += len(content)
            print(f"   ✓ Loaded {len(content)} characters")

        except Exception as e:
            print(f"❌ Error loading {file_path.name}: {e}")
            continue

    # Step 3: Create context summary
    # =============================
    final_context = "\n".join(combined_content)
    print("\n✅ DOCUMENT LOADING COMPLETE")
    print(f"   Total documents: {len(md_files)}")
    print(f"   Total characters: {total_chars:,}")
    print(f"   Context length: {len(final_context):,}")

    return final_context

def create_rag_chatbot_chain(document_context: str, llm):
    """
    Create a RAG chatbot chain that uses document content as context.

    This demonstrates the core RAG pattern:
    1. System prompt establishes the AI's role and knowledge source
    2. Document context is injected as part of the system knowledge
    3. User questions are answered using both LLM knowledge + document context

    Args:
        document_context: Combined content from all loaded documents

    Returns:
        Configured LCEL chain for document-aware conversations
    """

    # RAG Concept: System Prompt Engineering
    # =====================================
    # The system prompt is crucial in RAG systems because it:
    # - Establishes the AI's role (document expert)
    # - Instructs how to use the provided context
    # - Sets expectations for answer quality and sourcing
    # - {document_context[:8000]} is the first 8000 characters of the document context

    # DEBUG: Check context size and model compatibility
    context_size = len(document_context[:400000])
    total_size = len(document_context)

    print(f"🔍 DEBUG: System prompt context: {context_size:,} characters")
    print(f"🔍 DEBUG: Total document size: {total_size:,} characters")
    print(f"🔍 DEBUG: Model context limit: ~400k tokens ≈ 800k characters")

    # WARNING: Large context might cause issues
    if context_size > 300000:  # ~150k tokens
        print("⚠️  WARNING: Very large context may cause API issues")
        print("   Consider reducing to 100k-200k characters for stability")
        print("   Current context: 400k chars ≈ 200k tokens")
        print("   Safe range: 100k-200k chars ≈ 50k-100k tokens")

# SYSTEM PROMPT:
    system_prompt = f"""You are an expert analyst and document specialist. 
IMPORTANT INSTRUCTIONS:
- Use the provided document content as your primary knowledge source
- Always reference specific information from the documents when possible
- If information isn't in the documents, acknowledge this limitation. Say you don't know. Dont make up information.
- Provide accurate, factual answers based on the document content
- Structure your answers clearly and cite relevant sections when helpful
- Be comprehensive but concise - focus on what's asked

Remember: Your knowledge comes from these specific documents. Stay within their scope.
    
You have access to the following company documents and reports: {document_context[:100000]}

"""

    # Create the chat prompt template
    # ==============================
    # This is where RAG magic happens - we combine:
    # 1. System context (document knowledge)
    # 2. Conversation history (for multi-turn chats)
    # 3. Current user question

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        # MessagesPlaceholder allows for conversation history
        # This enables multi-turn conversations about the documents
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{question}")
    ])

    # Create the chain: Prompt → LLM → Parser (LLM passed in from main)
    # ======================================
    # This is the core RAG execution pattern
    parser = StrOutputParser()
    chain = prompt | llm | parser

    return chain

def interactive_rag_chatbot(chain, config: RunnableConfig, llm):
    """
    Interactive CLI for chatting with documents.

    This demonstrates how RAG systems provide interactive access to document knowledge.

    Args:
        chain: The configured RAG chatbot chain
        config: Runnable configuration for tracing and metadata
    """

    print("\n🤖 RAG DOCUMENT CHATBOT READY")
    print("=" * 50)
    print("💡 Ask questions about the loaded documents!")
    print("📋 Example questions:")
    print("   • 'What is ING's strategy for 2024?'")
    print("   • 'Summarize the financial performance'")
    print("   • 'Who are the Executive Board members?'")
    print("   • 'What sustainability initiatives are mentioned?'")
    print("   • 'Type 'quit' or 'exit' to end the chat")
    print("=" * 50)

    # Chat loop - this is where RAG interaction happens
    # ================================================
    # In a real RAG system, this might be:
    # - A web interface (Streamlit, Gradio)
    # - A Slack bot or Discord bot
    # - An API endpoint
    # - Integrated into a larger application

    chat_history = []

    while True:
        try:
            # Get user input
            question = input("\n❓ Your question: ").strip()

            if not question:
                continue

            # Check for exit commands
            if question.lower() in ['quit', 'exit', 'bye', 'q']:
                print("👋 Goodbye! Thanks for chatting about the documents.")
                break

            # RAG Concept: Query Processing
            # =============================
            # In real RAG systems, this is where you might:
            # - Extract keywords from the question
            # - Search a vector database for relevant chunks
            # - Rank and select the most relevant information
            # - Construct the context for the LLM

            print("🤔 Thinking about your question...")
            print(f"📄 Context available: {len(chat_history)} previous exchanges")

            # DEBUG: Show what we're sending
            print(f"🔍 Sending question: '{question[:50]}{'...' if len(question) > 50 else ''}'")
            print(f"🔍 Chat history length: {len(chat_history[-6:])} messages")

            # Execute the RAG chain
            # ====================
            # This is where the "Generation" part of RAG happens
            # The LLM combines its knowledge with document context

            try:
                print("🔄 Calling LLM API...")
                response = chain.invoke({
                    "question": question,
                    "chat_history": chat_history[-6:]  # Keep last 6 exchanges for context
                }, config=config)

                # DEBUG: Check response details
                response_length = len(response) if response else 0
                print(f"✅ Response received: {response_length} characters")

                if not response or response.strip() == "":
                    print("⚠️  WARNING: Empty response from LLM!")
                    print(f"   Question: {question}")
                    print(f"   Chat history: {len(chat_history)} exchanges")
                    print(f"   Model: {llm.model_name}")
                    print("   This might indicate context overload or model issues")
                    continue

                # Update chat history for context
                chat_history.append(HumanMessage(content=question))
                chat_history.append(SystemMessage(content=response))

                # Display the response
                print("\n✨ Answer:")
                print(response)

            except Exception as e:
                print(f"❌ API Error: {e}")
                print(f"   Error type: {type(e).__name__}")
                if hasattr(e, 'status_code'):
                    print(f"   Status code: {e.status_code}")
                if hasattr(e, 'response'):
                    print(f"   Response: {e.response}")
                print("   This might indicate:")
                print("   - Model doesn't exist or isn't accessible")
                print("   - Context too large for model")
                print("   - API key issues")
                print("   - Network connectivity problems")
                continue

        except KeyboardInterrupt:
            print("\n\n👋 Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again or type 'quit' to exit.")

def main():
    """
    Main function demonstrating RAG chatbot with document context.

    This script shows the complete RAG workflow:
    1. Document ingestion (loading markdown files)
    2. Context creation (combining documents)
    3. Chatbot setup (RAG chain configuration)
    4. Interactive Q&A (user interface)
    """

    # Check API key (required for LLM calls)
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: Please set OPENAI_API_KEY in your environment.")
        print("   export OPENAI_API_KEY='your-api-key-here'")
        sys.exit(1)

    print("🚀 STARTING RAG DOCUMENT CHATBOT")
    print("=" * 60)

    # Step 1: Load documents
    # ====================
    # RAG Foundation: Without documents, there's no "retrieval" to augment generation
    document_context = load_markdown_documents()

    if not document_context:
        print("❌ Cannot proceed without document context.")
        return

    # Step 2: Create RAG chatbot chain
    # ==============================
    # This is where we build the "Retrieval-Augmented Generation" system
    print("\n🔧 BUILDING RAG CHATBOT CHAIN")
    print("=" * 50)

    llm = ChatOpenAI(
        model="gpt-5-mini",  # Keep the requested model
        temperature=1,      # Lower temperature for factual accuracy
        max_tokens=1000       # Reasonable response length for document answers
    )

    rag_chain = create_rag_chatbot_chain(document_context, llm)

    # Step 3: Configure tracing and metadata
    # ====================================
    # Important for debugging and monitoring RAG systems
    config = RunnableConfig(
        tags=["rag", "document-chatbot", "lcel"],
        metadata={
            "project": "rag-learning",
            "script": "1.8_RAG_pdf_loading",
            "context_length": len(document_context),
            "model": "gpt-4o-mini"
        },
        run_name="rag_document_chatbot"
    )

    # Step 4: Interactive chat
    # ======================
    # This is where users interact with the RAG system
    interactive_rag_chatbot(rag_chain, config, llm)

    print("\n✅ RAG CHATBOT SESSION ENDED")

# RAG Learning Summary:
# ====================
# This script demonstrates fundamental RAG concepts:
#
# 1. DOCUMENT INGESTION: Loading and preprocessing documents
#    - File discovery and reading
#    - Content combination and formatting
#    - Context preparation for LLM consumption
#
# 2. CONTEXT CREATION: Building document-aware prompts
#    - System prompt engineering for document expertise
#    - Context injection and management
#    - Conversation history for multi-turn chats
#
# 3. RETRIEVAL-AUGMENTED GENERATION: Combining documents + LLM
#    - Document context as "retrieved" information
#    - LLM generation augmented with document knowledge
#    - Interactive Q&A interface
#
# 4. CONTEXT MANAGEMENT: Handling large document collections
#    - Balancing context length vs. model limits
#    - Conversation history management
#    - Response quality optimization
#
# Next Steps in RAG Learning:
# - Chunking: Breaking large documents into smaller pieces
# - Vector Stores: Storing document chunks for efficient retrieval
# - Semantic Search: Finding relevant chunks based on query similarity
# - Advanced RAG: Combining multiple retrieval strategies

if __name__ == "__main__":
    main()
