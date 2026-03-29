"""OpenAI agent with tool calling for RAG search and web search."""

import json
from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL, SYSTEM_PROMPT
from rag import search_knowledge_base
from web_search import search_medical

# Tool definitions for OpenAI function calling
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the urology Q&A knowledge base for relevant pre-op and "
                "post-op patient information. Use this FIRST for any patient question. "
                "The results may need verification against authoritative sources."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The patient's question or search query about urology procedures.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current medical information from authoritative sources "
                "(AUA, EAU, NHS, MedlinePlus, Mayo Clinic, etc.). Use this to verify "
                "knowledge base answers, find updated guidelines, or when the knowledge "
                "base lacks relevant information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for medical information.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


def _execute_tool(
    tool_name: str,
    arguments: dict,
    faiss_index,
    qa_data: list[dict],
    openai_client: OpenAI,
) -> str:
    """Execute a tool call and return the result as a string."""
    if tool_name == "search_knowledge_base":
        results = search_knowledge_base(
            query=arguments["query"],
            index=faiss_index,
            qa_data=qa_data,
            client=openai_client,
        )
        if not results:
            return json.dumps(
                {"results": [], "note": "No relevant entries found in knowledge base."}
            )
        return json.dumps({"results": results}, indent=2)

    elif tool_name == "web_search":
        results = search_medical(query=arguments["query"])
        if not results:
            return json.dumps({"results": [], "note": "No web results found."})
        return json.dumps({"results": results}, indent=2)

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def chat(
    messages: list[dict],
    faiss_index,
    qa_data: list[dict],
    openai_client: OpenAI,
) -> tuple[str, list[dict]]:
    """Run a full agent turn with tool calling. Returns (assistant_reply, sources_used)."""
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    sources_used = []

    # Allow up to 5 tool-calling rounds
    for _ in range(5):
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=full_messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        choice = response.choices[0]

        if choice.finish_reason == "stop" or not choice.message.tool_calls:
            return choice.message.content or "", sources_used

        # Process tool calls
        full_messages.append(choice.message)

        for tool_call in choice.message.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            result = _execute_tool(
                fn_name, fn_args, faiss_index, qa_data, openai_client
            )

            # Track sources
            parsed = json.loads(result)
            if fn_name == "search_knowledge_base" and parsed.get("results"):
                for r in parsed["results"]:
                    sources_used.append(
                        {
                            "type": "knowledge_base",
                            "question": r["question"],
                            "score": r["relevance_score"],
                        }
                    )
            elif fn_name == "web_search" and parsed.get("results"):
                for r in parsed["results"]:
                    sources_used.append(
                        {
                            "type": "web",
                            "title": r["title"],
                            "url": r["url"],
                        }
                    )

            full_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    # Fallback if max rounds reached
    return (
        "I'm sorry, I wasn't able to complete my research. Please try rephrasing your question.",
        sources_used,
    )
