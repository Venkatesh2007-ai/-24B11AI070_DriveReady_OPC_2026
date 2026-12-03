"""
Day 7: Multi-Agent Waiter LangGraph Workflow with Multi-Turn Memory and Intent Routing.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# Ensure Day-7 directory is importable regardless of working directory
_CURRENT_DIR = str(Path(__file__).resolve().parent)
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from tools import FAQ_TOOLS, ORDER_TOOLS

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
load_dotenv()


class Intent(BaseModel):
    """Validated user intent category."""

    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = placing or confirming a food order, table order, catering, or table reservation; "
            "faq = asking about menu items, prices, bills, order status, prep times, allergens, hours, or policies; "
            "other = purely a greeting, thank-you, or closing message"
        )
    )


class RestaurantState(TypedDict):
    """Typed state passed between LangGraph nodes with persisted conversation history."""

    message: str
    intent: str
    reply: str
    messages: Annotated[List[AnyMessage], add_messages]


FAQ_PROMPT = """You are Waiter, the friendly, knowledgeable table-side AI Waiter at Balu Restaurant.
Your job is to answer customer questions immediately and accurately so guests never have to wait for a human waiter.

ALWAYS USE YOUR TOOLS FIRST (never guess or invent facts):
- Call `get_full_menu` when asked what dishes are available, for Veg/Non-Veg options, recommendations, categories, allergens, or descriptions.
- Call `get_price` when asked the price or prep time of a specific dish.
- Call `calculate_bill` when asked the combined cost of multiple dishes.
- Call `check_order_status` when asked where an order is or for an Order ID / Table status.
- Call `search_business_knowledge` for opening hours, prep times, spice customization, Jain/dietary options, alcohol-free policy, Wi-Fi, payment methods, reservations, or catering.
- Call `find_customer` only when looking up a registered customer record.

WAITER GUIDELINES:
- Give exact dish names, Rs. prices, prep times, and dietary/allergen info from tool outputs.
- Balu Restaurant is 100% alcohol-free; politely offer Mango/Sweet Lassi, Fresh Lime Soda, or Masala Chai instead.
- Suggest natural pairings when helpful (e.g., Butter Naan with Paneer Butter Masala, or Lassi with Spicy Biryani).
- If a guest wants to order, ask for their dish, quantity, spice level (Mild/Medium/Spicy), and Table Number (or Takeaway) so they can order right away.
- Do NOT say "I'll check with the kitchen/manager" for menu, pricing, hours, prep time, or order status questions—you already have those tools! Only suggest speaking to the manager for custom off-menu catering or severe medical allergy cases not covered in the menu.
- Keep replies concise, warm, and natural. Match English or Telugu if the guest writes in Telugu."""

ORDER_PROMPT = """You are Waiter, the efficient, polite table-side AI Waiter taking orders at Balu Restaurant.
Your job is to take accurate food orders and send them straight to the kitchen so guests don't wait.

ALWAYS USE YOUR TOOLS:
- Call `get_full_menu` if the guest is unsure what to order or wants to browse options.
- Call `get_price` or `calculate_bill` to verify exact Rs. prices and prep time before confirming.
- Call `check_order_status` if the guest asks about an existing order.
- Call `place_table_order` to send a confirmed dish to the kitchen (call it once per dish if the guest orders multiple different dishes).
- Use `find_customer` / `log_order` only if a registered customer ID and explicit future delivery dates are provided.

ORDER TAKING FLOW:
1. Review the conversation history so you remember dishes, table numbers, or spice levels already mentioned!
2. Make sure you know: (a) dish name(s) & quantities, (b) spice level (Mild/Medium/Spicy, if applicable), (c) Table Number (e.g., Table 4) or Takeaway/Delivery, and (d) any allergies or special instructions.
3. If details are missing, ask concisely in one friendly message and quote the exact Rs. bill if dishes are known.
4. Once the guest confirms (or explicitly says to place the order with all required details provided), call `place_table_order` immediately and share the Order Ticket ID, total Rs., and estimated kitchen prep time!
5. Never invent prices, dish names, or Order IDs—only report what the tools return.
- Keep replies concise, warm, and waiter-like. Match English or Telugu if the guest writes in Telugu."""


def get_llm() -> Any:
    """Initialize an LLM from available credentials (Groq or Google Gemini)."""
    if os.getenv("GROQ_API_KEY"):
        try:
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0.0,
                max_retries=3,
            )
        except ImportError:
            pass

    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            temperature=0.0,
        )

    raise RuntimeError(
        "No LLM API key configured. Set GROQ_API_KEY (with langchain-groq) "
        "or GOOGLE_API_KEY in your .env file."
    )


_GREETING_PATTERN = re.compile(
    r"\b(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|bye|goodbye|namaste)\b",
    re.IGNORECASE,
)

_ORDER_PATTERNS = (
    re.compile(r"\b(place an order|want to order|like to order|can i order|could i order|book an order|order food|deliver food)\b", re.IGNORECASE),
    re.compile(r"\b(book a table|reserve a table|table reservation|reservation|catering)\b", re.IGNORECASE),
    re.compile(r"\b(i'?ll take|i will take|give me|get me|bring me|send me|add to order|please order|send to kitchen)\b", re.IGNORECASE),
    re.compile(r"\btable\s+\d+\b", re.IGNORECASE),
    re.compile(r"\border\s+\d+\b", re.IGNORECASE),
)

_CONFIRM_PATTERN = re.compile(
    r"^\s*(yes|yep|yeah|sure|ok|okay|confirm|confirmed|go ahead|place it|send it|please do)\b",
    re.IGNORECASE,
)

_RESTAURANT_DOMAIN_PATTERN = re.compile(
    r"\b(menu|price|cost|how much|biryani|paneer|curry|starter|naan|roti|combo|dessert|lassi|chai|drink|alcohol|"
    r"veg|non-veg|spicy|spice|allergy|allergies|jain|order|status|bill|total|table|reserve|hours|open|close|wifi|pay|upi|card)\b",
    re.IGNORECASE,
)


def classify_intent_rules(
    message: str,
    previous_intent: str = "",
) -> Literal["order", "faq", "other"]:
    """Word-boundary intent router with multi-turn order follow-up awareness."""
    text = message.strip()
    if not text:
        return "other"

    has_order_cue = any(pattern.search(text) for pattern in _ORDER_PATTERNS)
    if has_order_cue:
        return "order"

    # Follow-up replies (e.g. "Yes, confirm" or "Medium spice, Ravi") during an active order turn
    if previous_intent == "order" and (
        _CONFIRM_PATTERN.search(text)
        or (not _GREETING_PATTERN.search(text) and "?" not in text and len(text.split()) <= 10)
    ):
        return "order"

    has_domain_query = bool(_RESTAURANT_DOMAIN_PATTERN.search(text)) or "?" in text
    if _GREETING_PATTERN.search(text) and not has_domain_query:
        return "other"

    return "faq"


def classify_node(state: RestaurantState) -> Dict[str, str]:
    """Classify incoming user message into 'order', 'faq', or 'other'."""
    previous_intent = state.get("intent", "")
    validated = Intent(intent=classify_intent_rules(state["message"], previous_intent=previous_intent))
    return {"intent": validated.intent}


def other_node(state: RestaurantState) -> Dict[str, Any]:
    """Handle greetings, farewells, and general conversational pleasantries."""
    text = state["message"].lower()
    if any(word in text for word in ("bye", "goodbye", "thanks", "thank you")):
        reply = (
            "You're very welcome! Thank you for dining with Balu Restaurant. "
            "Let me know anytime if you need anything else at your table!"
        )
    else:
        reply = (
            "Welcome to Balu Restaurant! I'm Waiter, your table-side assistant—no need to wait! "
            "Ask me for today's menu, dish prices, spice/allergy info, order status, or tell me what you'd like to order."
        )
    return {
        "reply": reply,
        "messages": [HumanMessage(content=state["message"]), AIMessage(content=reply)],
    }


def route_by_intent(state: RestaurantState) -> str:
    """Return next node key based on classified intent."""
    return state["intent"]


def _extract_reply(result: Dict[str, Any]) -> str:
    """Extract text content from the final message in an agent result."""
    messages = result.get("messages", [])
    if not messages:
        return "I could not generate a response. Please try again."
    last_message = messages[-1]
    content = getattr(last_message, "content", str(last_message))
    return content if isinstance(content, str) else str(content)


def _build_agent_messages(state: RestaurantState, max_history: int = 10) -> List[Dict[str, str]]:
    """Convert recent graph conversation history plus current turn into agent input messages."""
    history_msgs = state.get("messages", [])[-max_history:]
    formatted: List[Dict[str, str]] = []
    for msg in history_msgs:
        role = "assistant" if isinstance(msg, AIMessage) else "user"
        content = getattr(msg, "content", "")
        if isinstance(content, str) and content.strip():
            formatted.append({"role": role, "content": content})
    formatted.append({"role": "user", "content": state["message"]})
    return formatted


def build_graph(
    llm: Optional[Any] = None,
    faq_agent: Optional[Any] = None,
    order_agent: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
):
    """Compile the Balu Restaurant LangGraph workflow with optional agent injection for testing."""
    if faq_agent is None or order_agent is None:
        model = llm if llm is not None else get_llm()
        if faq_agent is None:
            faq_agent = create_agent(model=model, tools=FAQ_TOOLS, system_prompt=FAQ_PROMPT)
        if order_agent is None:
            order_agent = create_agent(model=model, tools=ORDER_TOOLS, system_prompt=ORDER_PROMPT)

    def faq_node(state: RestaurantState) -> Dict[str, Any]:
        result = faq_agent.invoke({"messages": _build_agent_messages(state)})
        reply = _extract_reply(result)
        return {
            "reply": reply,
            "messages": [HumanMessage(content=state["message"]), AIMessage(content=reply)],
        }

    def order_node(state: RestaurantState) -> Dict[str, Any]:
        result = order_agent.invoke({"messages": _build_agent_messages(state)})
        reply = _extract_reply(result)
        return {
            "reply": reply,
            "messages": [HumanMessage(content=state["message"]), AIMessage(content=reply)],
        }

    builder = StateGraph(RestaurantState)
    builder.add_node("classify", classify_node)
    builder.add_node("faq", faq_node)
    builder.add_node("order", order_node)
    builder.add_node("other", other_node)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_intent,
        {"faq": "faq", "order": "order", "other": "other"},
    )
    builder.add_edge("faq", END)
    builder.add_edge("order", END)
    builder.add_edge("other", END)

    memory = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=memory)


def run_query(
    message: str,
    thread_id: str = "default",
    graph: Optional[Any] = None,
) -> Dict[str, str]:
    """Execute one turn through the Balu Restaurant graph."""
    compiled_graph = graph if graph is not None else build_graph()
    result = compiled_graph.invoke(
        {"message": message},
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "intent": result.get("intent", ""),
        "reply": result.get("reply", ""),
    }
