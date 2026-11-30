"""
Day 6: Multi-Agent Orchestration & Intent Routing with LangGraph
Balu Restaurant Workflow: StateGraph Architecture, Intent-Based Routing,
Specialized Sub-Agents (FAQ & Order Intake), and State Streaming.
"""

import os
import json
import getpass
from typing import Optional, Literal, Dict, Any, List
from typing_extensions import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Setup Groq API Key
if "GROQ_API_KEY" not in os.environ:
    try:
        from google.colab import userdata
        os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    except Exception:
        api_key = getpass.getpass("Enter your Groq API key: ")
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key

try:
    from langchain_groq import ChatGroq
    from langchain.tools import tool
    from langchain.agents import create_agent
    from langgraph.graph import StateGraph, START, END
except ImportError:
    raise ImportError("Please install dependencies: pip install langchain langchain-groq langgraph pydantic")

# Initialize ChatGroq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)

# ---------------------------------------------------------------------------
# Google Sheets Setup (with In-Memory Fallback for Local / Non-Colab Execution)
# ---------------------------------------------------------------------------
worksheets: Dict[str, Any] = {}

class LocalWorksheetFallback:
    """Mock worksheet providing get_all_records and append_row for local execution."""
    def __init__(self, title: str, headers: List[str]):
        self.title = title
        self.headers = headers
        self.data: List[List[Any]] = [headers]

    def get_all_records(self) -> List[Dict[str, Any]]:
        if len(self.data) < 2:
            return []
        keys = self.data[0]
        return [dict(zip(keys, row)) for row in self.data[1:]]

    def get_all_values(self) -> List[List[Any]]:
        return self.data

    def append_row(self, row: List[Any]):
        self.data.append(row)


def init_storage():
    """Initialize Google Sheets via gspread or fallback to in-memory store."""
    global worksheets
    try:
        from google.colab import auth
        from google.auth import default
        import gspread

        auth.authenticate_user()
        creds, _ = default()
        gc = gspread.authorize(creds)
        sheet_name = "Balu Restaurant Day6 Practice"
        try:
            sh = gc.open(sheet_name)
        except gspread.SpreadsheetNotFound:
            sh = gc.create(sheet_name)

        headers_map = {
            "customers": ["id", "customer_code", "name", "phone", "notes", "created_at", "updated_at"],
            "orders": [
                "id", "order_number", "customer_id", "item_name", "order_date",
                "delivery_date", "status", "price", "advance", "notes", "special_instructions",
                "server_id", "server_name", "prep_status", "delivery_status",
                "delivery_fee", "dish_photo", "spice_level", "group_id", "combo_label",
                "created_at", "updated_at"
            ],
            "price_settings": [
                "id", "biryani_price", "paneer_price", "combo_price",
                "curry_price", "starter_price", "dessert_price", "updated_at"
            ]
        }
        existing = [w.title for w in sh.worksheets()]
        for t, h in headers_map.items():
            if t in existing:
                ws = sh.worksheet(t)
                if not ws.get_all_values():
                    ws.append_row(h)
            else:
                ws = sh.add_worksheet(title=t, rows=1000, cols=len(h))
                ws.append_row(h)
            worksheets[t] = ws

        if len(worksheets["price_settings"].get_all_values()) < 2:
            worksheets["price_settings"].append_row(["default", 300, 250, 600, 220, 200, 150, ""])

        print(f"Connected to Google Sheets: {sh.url}")
    except Exception:
        # Local fallback
        headers_map = {
            "customers": ["id", "customer_code", "name", "phone", "notes", "created_at", "updated_at"],
            "orders": [
                "id", "order_number", "customer_id", "item_name", "order_date",
                "delivery_date", "status", "price", "advance", "notes", "special_instructions",
                "server_id", "server_name", "prep_status", "delivery_status",
                "delivery_fee", "dish_photo", "spice_level", "group_id", "combo_label",
                "created_at", "updated_at"
            ],
            "price_settings": [
                "id", "biryani_price", "paneer_price", "combo_price",
                "curry_price", "starter_price", "dessert_price", "updated_at"
            ]
        }
        for t, h in headers_map.items():
            worksheets[t] = LocalWorksheetFallback(t, h)
        worksheets["price_settings"].append_row(["default", 300, 250, 600, 220, 200, 150, ""])
        worksheets["customers"].append_row(["C001", "CUST-001", "Ravi Kumar", "9876543210", "Regular", "2026-11-26", ""])
        worksheets["customers"].append_row(["C002", "CUST-002", "Suresh", "9123456780", "New", "2026-11-26", ""])


init_storage()

# ---------------------------------------------------------------------------
# Business Tools & Pydantic Order Schema
# ---------------------------------------------------------------------------
class RestaurantOrder(BaseModel):
    id: Optional[str] = None
    order_number: Optional[str] = None
    customer_id: Optional[str] = None
    item_name: Optional[str] = None
    order_date: Optional[str] = None
    delivery_date: Optional[str] = None
    status: Literal["Pending", "Preparing", "Ready", "Delivered", "Cancelled"] = "Pending"
    price: Optional[float] = Field(default=None, ge=0)
    advance: Optional[float] = Field(default=0, ge=0)
    notes: Optional[str] = ""
    special_instructions: Optional[str] = ""
    server_id: Optional[str] = ""
    server_name: Optional[str] = ""
    prep_status: Literal["Pending", "In Kitchen", "Ready"] = "Pending"
    delivery_status: Literal["Pending", "Out for Delivery", "Delivered"] = "Pending"
    delivery_fee: Optional[float] = Field(default=None, ge=0)
    dish_photo: Optional[str] = ""
    spice_level: Optional[str] = ""
    group_id: Optional[str] = ""
    combo_label: Optional[str] = ""


def read_prices() -> Dict[str, float]:
    rows = worksheets["price_settings"].get_all_records()
    if not rows:
        return {}
    row = rows[-1]
    return {
        "biryani": float(row.get("biryani_price") or 0),
        "paneer": float(row.get("paneer_price") or 0),
        "combo": float(row.get("combo_price") or 0),
        "curry": float(row.get("curry_price") or 0),
        "starter": float(row.get("starter_price") or 0),
        "dessert": float(row.get("dessert_price") or 0),
    }


@tool
def get_price(item_name: str, quantity: int = 1) -> str:
    """Look up the configured base price for biryani, paneer, combo, curry, starter, or dessert."""
    if quantity < 1:
        return "Quantity must be at least 1."
    key = item_name.lower().strip()
    aliases = {
        "biryanis": "biryani", "chicken biryani": "biryani", "pulao": "biryani",
        "paneer butter masala": "paneer", "combos": "combo", "curries": "curry",
        "starters": "starter", "desserts": "dessert", "meal combo": "combo"
    }
    key = aliases.get(key, key)
    prices = read_prices()
    if key not in prices:
        return "Price category not found. Please confirm with the restaurant manager."
    if not prices[key]:
        return f"No price is configured for {key}."
    return f"Configured base price for {quantity} {key}(s): Rs. {prices[key] * quantity:.2f}. Confirm final custom price with the manager."


@tool
def find_customer(search_text: str) -> str:
    """Find an existing Balu Restaurant customer by name, phone number or customer ID."""
    rows = worksheets["customers"].get_all_records()
    q = search_text.lower().strip()
    if not q:
        return "Please provide a customer name, phone number or ID."
    matches = [
        r for r in rows
        if q in str(r.get("id", "")).lower()
        or q in str(r.get("name", "")).lower()
        or q in str(r.get("phone", ""))
    ]
    return str(matches[:10]) if matches else "No matching customer found."


@tool
def log_order(
    id: str,
    customer_id: str,
    item_name: str,
    order_date: str,
    delivery_date: str,
    special_instructions: str,
    price: float,
    advance: float = 0,
    notes: str = "",
    server_id: str = "",
    server_name: str = "",
    spice_level: str = "",
    group_id: str = "",
    combo_label: str = ""
) -> str:
    """Save one confirmed restaurant order to the orders worksheet. Use only after customer ID, item name, dates, instructions and agreed price are confirmed."""
    try:
        record = RestaurantOrder(
            id=id, customer_id=customer_id, item_name=item_name,
            order_date=order_date, delivery_date=delivery_date,
            special_instructions=special_instructions, price=price, advance=advance,
            notes=notes, server_id=server_id, server_name=server_name,
            spice_level=spice_level, group_id=group_id, combo_label=combo_label
        )
        worksheets["orders"].append_row([
            record.id, record.order_number or "", record.customer_id,
            record.item_name, record.order_date, record.delivery_date,
            record.status, record.price, record.advance, record.notes,
            record.special_instructions, record.server_id, record.server_name,
            record.prep_status, record.delivery_status,
            record.delivery_fee or "", record.dish_photo or "",
            record.spice_level, record.group_id, record.combo_label, "", ""
        ])
        return f"Order {record.id} saved successfully for customer {record.customer_id}."
    except Exception as e:
        return f"Order was not saved: {e}"


# ---------------------------------------------------------------------------
# Intent Schema & State Definition
# ---------------------------------------------------------------------------
class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = customer wants to place a food order, catering request, or table reservation; "
            "faq = asks about dish prices, menu items, opening hours, policies, or restaurant info; "
            "other = greeting or unrelated message"
        )
    )

classifier = llm.with_structured_output(Intent)

class RestaurantState(TypedDict):
    message: str
    intent: str
    reply: str


# ---------------------------------------------------------------------------
# Specialized Sub-Agents (FAQ Agent & Order Agent)
# ---------------------------------------------------------------------------
FAQ_PROMPT = """You answer customer questions for Balu Restaurant.
Use get_price for configured menu prices and find_customer only when a customer lookup is needed.
Never invent prices, menu items, opening hours, delivery promises or policies.
If the information is not available, say that the restaurant manager or chef must confirm it.
Be concise and friendly. Reply in English or Telugu according to the customer's language."""

ORDER_PROMPT = """You assist customers who want to place a food order, catering booking, or reservation at Balu Restaurant.
Use get_price to check a configured base price and find_customer to look up an existing customer when needed.
Collect the dish/item name, customer details/ID, delivery or reservation time, dietary/spice preferences,
and any special instructions. Ask for missing information one question at a time.
Never guess instructions, dates, customer IDs or prices.
IMPORTANT: Do not call log_order until the customer has confirmed all required details
and the agreed price. In this practice workflow, focus on collecting and confirming details.
Be concise and friendly. Reply in English or Telugu according to the customer's language."""

faq_agent = create_agent(
    model=llm,
    tools=[get_price, find_customer],
    system_prompt=FAQ_PROMPT
)

order_agent = create_agent(
    model=llm,
    tools=[get_price, find_customer, log_order],
    system_prompt=ORDER_PROMPT
)


# ---------------------------------------------------------------------------
# Graph Nodes & Routing Functions
# ---------------------------------------------------------------------------
def classify_node(state: RestaurantState) -> dict:
    """Classify user query into 'order', 'faq', or 'other'."""
    message = state["message"].lower().strip()

    other_phrases = [
        "hello", "hi", "good morning",
        "good afternoon", "good evening",
        "thanks", "thank you", "bye", "goodbye"
    ]

    order_phrases = [
        "place an order", "want to order",
        "i want to order", "book an order",
        "book a table", "reserve a table",
        "catering", "order food", "deliver food"
    ]

    if any(p in message for p in other_phrases):
        intent = "other"
    elif any(p in message for p in order_phrases):
        intent = "order"
    else:
        intent = "faq"

    validated = Intent(intent=intent)
    return {"intent": validated.intent}


def ask_agent(agent, message: str) -> str:
    result = agent.invoke({
        "messages": [{"role": "user", "content": message}]
    })
    return result["messages"][-1].content


def faq_node(state: RestaurantState) -> dict:
    return {"reply": ask_agent(faq_agent, state["message"])}


def order_node(state: RestaurantState) -> dict:
    return {"reply": ask_agent(order_agent, state["message"])}


def other_node(state: RestaurantState) -> dict:
    return {
        "reply": (
            "Welcome to Balu Restaurant! I can help with menu questions, "
            "food prices, table reservations and placing orders. How can I help?"
        )
    }


def route_by_intent(state: RestaurantState) -> str:
    return state["intent"]


# ---------------------------------------------------------------------------
# StateGraph Compilation
# ---------------------------------------------------------------------------
builder = StateGraph(RestaurantState)

builder.add_node("classify", classify_node)
builder.add_node("faq", faq_node)
builder.add_node("order", order_node)
builder.add_node("other", other_node)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_by_intent,
    {
        "faq": "faq",
        "order": "order",
        "other": "other"
    }
)

builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()


# ---------------------------------------------------------------------------
# Execution & Test Suite
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("DAY 6: Multi-Agent Workflow Compiled Successfully")
    print("=" * 60)

    test_messages = [
        "What is the current base price of a biryani?",
        "I want to place an order for one family pack biryani. What details do you need?",
        "Hello, good morning!"
    ]

    for message in test_messages:
        print("\n" + "=" * 60)
        print("CUSTOMER:", message)
        print("--- STREAMED NODE UPDATES ---")

        initial_state = {
            "message": message,
            "intent": "",
            "reply": ""
        }

        for update in graph.stream(initial_state, stream_mode="updates"):
            print(update)

        final_state = graph.invoke(initial_state)
        print("\n--- FINAL RESULT ---")
        print("Intent:", final_state["intent"])
        print("Reply:", final_state["reply"])

    extra_tests = [
        "I want to place an order for one starter and one biryani combo.",
        "How much does a paneer curry cost?",
        "Thanks, bye!"
    ]

    print("\n" + "=" * 60)
    print("DAY 6: Extra Routing Evaluation")
    print("=" * 60)
    for message in extra_tests:
        result = graph.invoke({
            "message": message,
            "intent": "",
            "reply": ""
        })
        print("\nCustomer:", message)
        print("Intent:", result["intent"])
        print("Reply:", result["reply"])
