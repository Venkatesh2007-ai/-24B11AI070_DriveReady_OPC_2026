"""
Day 5: Retrieval-Augmented Generation (RAG), ChromaDB & Thread-Isolated Agents
Balu Restaurant Assistant: Vector Embeddings, Restaurant Knowledge Retrieval,
LangChain Tools, and LangGraph State Checkpointing.
"""

import os
import json
import getpass
from typing import Optional, Literal, Dict, Any, List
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
    from langchain_core.documents import Document
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    raise ImportError(
        "Please install dependencies: pip install langchain langchain-groq pydantic "
        "langchain-chroma langchain-huggingface sentence-transformers langgraph"
    )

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
        sheet_name = "Balu Restaurant Day5 Practice"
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
# Business Tools & Pydantic Schema
# ---------------------------------------------------------------------------
class RestaurantOrder(BaseModel):
    id: str = Field(min_length=1, description="Unique order ID")
    customer_id: str = Field(min_length=1, description="Existing customer ID")
    item_name: str = Field(min_length=1, description="Dish or item name")
    order_date: str = Field(min_length=1, description="YYYY-MM-DD")
    delivery_date: str = Field(min_length=1, description="YYYY-MM-DD")
    special_instructions: str = Field(min_length=1)
    price: float = Field(ge=0)
    advance: float = Field(default=0, ge=0)
    notes: str = ""
    spice_level: str = ""
    server_id: str = ""
    server_name: str = ""
    group_id: str = ""
    combo_label: str = ""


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
    """Get the base price for biryani, paneer, combo, curry, starter, or dessert.

    Use this tool when the restaurant staff or customer asks for a configured base price.
    Alcoholic beverages are not served by Balu Restaurant.

    Args:
        item_name: biryani, paneer, combo, curry, starter, or dessert.
        quantity: Number of dishes/portions.
    """
    if quantity < 1:
        return "Quantity must be at least 1."
    key = item_name.lower().strip()
    aliases = {
        "biryanis": "biryani", "chicken biryani": "biryani", "pulao": "biryani",
        "paneer butter masala": "paneer", "combos": "combo", "curries": "curry",
        "starters": "starter", "desserts": "dessert"
    }
    key = aliases.get(key, key)
    prices = read_prices()
    if key not in prices:
        return "No configured price for that item. Please confirm with Balu Restaurant."
    if prices[key] <= 0:
        return f"No price is configured for {key} yet."
    return f"{quantity} {key}(s): Rs. {prices[key] * quantity:.2f} (base price)"


@tool
def find_customer(search_text: str) -> str:
    """Find a Balu Restaurant customer by name, phone number or customer ID.

    Use before logging an order to identify an existing customer.

    Args:
        search_text: Customer name, phone number or customer ID.
    """
    q = search_text.lower().strip()
    if not q:
        return "Please provide a customer name, phone number or ID."
    rows = worksheets["customers"].get_all_records()
    matches = [
        row for row in rows
        if q in str(row.get("id", "")).lower()
        or q in str(row.get("name", "")).lower()
        or q in str(row.get("phone", "")).lower()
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
    """Validate and save one confirmed restaurant order to the Google Sheets orders tab.

    Use only after the customer ID, dish name, dates, special instructions and agreed price
    have been confirmed. One item is saved per row.

    Args:
        id: Unique order ID.
        customer_id: Existing customer ID.
        item_name: Dish or item being ordered.
        order_date: Order date in YYYY-MM-DD format.
        delivery_date: Delivery date in YYYY-MM-DD format.
        special_instructions: Confirmed dietary/order instructions.
        price: Agreed price.
        advance: Advance received, if any.
        notes: Additional notes.
        server_id: Assigned server ID, if any.
        server_name: Assigned server name, if any.
        spice_level: Spice level (Mild, Medium, Spicy).
        group_id: Shared ID for related combo items, if any.
        combo_label: Label for this item within a combo, if any.
    """
    try:
        record = RestaurantOrder(
            id=id, customer_id=customer_id, item_name=item_name,
            order_date=order_date, delivery_date=delivery_date,
            special_instructions=special_instructions, price=price, advance=advance,
            notes=notes, server_id=server_id, server_name=server_name,
            spice_level=spice_level, group_id=group_id, combo_label=combo_label
        )
        worksheets["orders"].append_row([
            record.id, "", record.customer_id, record.item_name,
            record.order_date, record.delivery_date, "Pending", record.price,
            record.advance, record.notes, record.special_instructions, record.server_id,
            record.server_name, "Pending", "Pending", "", "",
            record.spice_level, record.group_id, record.combo_label, "", ""
        ])
        return f"Order {record.id} saved successfully for customer {record.customer_id}."
    except Exception as e:
        return f"Order was not saved: {e}"


# ---------------------------------------------------------------------------
# Business Knowledge Base (RAG Chunks & Embeddings)
# ---------------------------------------------------------------------------
restaurant_facts = [
    "Balu Restaurant provides authentic dine-in, takeaway, and event catering services.",
    "Balu Restaurant specializes in authentic Hyderabadi Dum Biryani (Chicken, Mutton, and Veg).",
    "Balu Restaurant offers a wide range of vegetarian and non-vegetarian starters.",
    "Balu Restaurant serves traditional North Indian and South Indian curries.",
    "Balu Restaurant provides freshly baked tandoori breads including naan, roti, and paratha.",
    "Balu Restaurant offers delicious desserts including Gulab Jamun, Rasmalai, and Qubani ka Meetha.",
    "Customers can request customized spice levels (mild, medium, spicy) for their dishes.",
    "Customers can discuss dietary restrictions and allergen preferences before placing an order.",
    "Customers can make table reservations for family dinners and private parties in advance.",
    "Customers can choose between regular portions, family packs, and jumbo packs for biryani orders.",
    "Customers can request special catering packages for birthdays, weddings, and corporate events.",
    "Customers can order custom dessert platters and beverage assortments.",
    "Customers can track the preparation and delivery status of their food orders.",
    "Customers should inform the staff about any food allergies (such as peanuts, gluten, or dairy).",
    "Customers should contact Balu Restaurant to confirm prices, special daily menus, and delivery timings."
]

documents = [
    Document(
        page_content=fact,
        metadata={"fact_number": i + 1, "business": "Balu Restaurant"}
    )
    for i, fact in enumerate(restaurant_facts)
]

# Initialize Vector Store
vector_store = None
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_dir = os.path.join(os.path.expanduser("~"), ".chroma_balu_restaurant")
    collection_name = "balu_restaurant_knowledge"

    try:
        old_store = Chroma(
            collection_name=collection_name,
            persist_directory=chroma_dir,
            embedding_function=embedding_model
        )
        old_store.delete_collection()
    except Exception:
        pass

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=chroma_dir
    )
except Exception as e:
    print(f"Chroma/Embedding notice: {e}. Using simple keyword fallback.")


def retrieve_context(question: str, top_k: int = 4) -> str:
    """Retrieve relevant business facts from Chroma vector store or keyword fallback."""
    if vector_store is not None:
        try:
            results = vector_store.similarity_search(question, k=top_k)
            if results:
                return "\n".join(f"- {doc.page_content}" for doc in results)
        except Exception:
            pass

    # Simple keyword fallback if vector store is unavailable
    q_words = set(question.lower().split())
    matches = [
        f for f in restaurant_facts
        if any(w in f.lower() for w in q_words if len(w) > 3)
    ]
    if matches:
        return "\n".join(f"- {m}" for m in matches[:top_k])
    return "No relevant business information was found."


@tool
def search_business_knowledge(question: str) -> str:
    """Search Balu Restaurant's business knowledge for dining services, menu items,
    table reservations, catering packages, dietary preferences, order progress, and
    delivery enquiries. Use for general restaurant questions. This knowledge base
    does not contain confirmed real-time prices or guaranteed instant delivery promises.

    Args:
        question: The customer's or manager's restaurant question.
    """
    return retrieve_context(question)


# ---------------------------------------------------------------------------
# LangGraph Agent with RAG & Thread Checkpointing
# ---------------------------------------------------------------------------
SYSTEM = """You are the Balu Restaurant assistant.

TOOLS:
- Use get_price for configured base menu prices.
- Use find_customer to look up customers.
- Use log_order only after all required order details are known and confirmed.
- Use search_business_knowledge for general restaurant dining, menu, and policy questions.

RAG RULES:
- Use retrieved business facts as evidence when answering general restaurant questions.
- If the retrieved facts do not answer the question, say:
  'I don't have that information. Please confirm with Balu Restaurant.'
- Never invent dishes, prices, preparation times, shop timings or delivery promises.
- Balu Restaurant does NOT serve alcoholic beverages.
- Use get_price for actual configured prices; do not rely on a general fact for a price.

ORDER RULES:
- Never invent customer IDs, special instructions, dates or prices.
- Ask follow-up questions when required details are missing.
- Use log_order only after customer ID, item name, dates, instructions and agreed price
  have been confirmed.
- This notebook uses Google Sheets for practice; it is not connected to live Supabase.

Be clear, concise and friendly.
"""

checkpointer = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[get_price, find_customer, log_order, search_business_knowledge],
    system_prompt=SYSTEM,
    checkpointer=checkpointer
)


def chat_with_thread(message: str, thread_id: str = "customer_1") -> str:
    """Send user query to the agent maintaining thread-level isolation."""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}}
        )
        last_message = result["messages"][-1]
        content = getattr(last_message, "content", "")
        return content if isinstance(content, str) else str(content)
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Execution & Test Suite
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("DAY 5: Testing RAG Knowledge Retrieval & Agent Guardrails")
    print("=" * 60)

    test_questions = [
        "What dining and catering services do you offer?",
        "Can I customize the spice level of my dishes?",
        "Do you serve alcoholic beverages?",
        "What is the exact price of a biryani?",
        "Can you guarantee delivery in 10 minutes?"
    ]

    for question in test_questions:
        print("\nQUESTION:", question)
        print("ANSWER:", chat_with_thread(question, "test_customer"))

    print("\n" + "=" * 60)
    print("DAY 5: Thread Separation & Memory Isolation Test")
    print("=" * 60)
    print("Customer A (introducing):", chat_with_thread(
        "My name is Test Customer A.", "customer_A"
    ))
    print("Customer B (querying unshared name):", chat_with_thread(
        "What name did I tell you?", "customer_B"
    ))
    print("Customer A (querying own name):", chat_with_thread(
        "What name did I tell you?", "customer_A"
    ))
