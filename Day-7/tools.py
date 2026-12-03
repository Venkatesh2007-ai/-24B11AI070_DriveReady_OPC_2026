"""
Day 7: Waiter Tools, Data Persistence, Bill Calculation, and Knowledge Search for Balu Restaurant.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from langchain_core.tools import tool
from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parent / "data"


class RestaurantOrder(BaseModel):
    """Validated schema for a Balu Restaurant food or table order."""

    id: str = Field(min_length=1, description="Unique order ID")
    customer_id: str = Field(min_length=1, description="Customer ID or WALKIN")
    customer_name: str = Field(default="Walk-in Guest", description="Customer name")
    table_number: str = Field(default="Takeaway", description="Table number (e.g. Table 4) or Takeaway/Delivery")
    item_name: str = Field(min_length=1, description="Dish or menu item name")
    quantity: int = Field(default=1, ge=1, description="Number of portions or items")
    order_date: str = Field(min_length=1, description="Order date in YYYY-MM-DD format")
    delivery_date: str = Field(min_length=1, description="Delivery or reservation date in YYYY-MM-DD format")
    status: Literal["Pending", "Preparing", "Ready", "Delivered", "Cancelled"] = "Pending"
    price: float = Field(ge=0, description="Agreed total price in INR")
    advance: float = Field(default=0.0, ge=0, description="Advance payment received")
    spice_level: str = Field(default="Medium", description="Preferred spice level (Mild, Medium, Spicy)")
    special_instructions: str = Field(min_length=1, description="Dietary or preparation instructions")
    notes: str = Field(default="", description="Additional order notes")


def _read_json(filename: str, default: Any) -> Any:
    """Load JSON data from DATA_DIR, returning default if the file is missing."""
    path = DATA_DIR / filename
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(filename: str, payload: Any) -> None:
    """Persist JSON data to DATA_DIR, creating parent directories if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_menu() -> Dict[str, Any]:
    """Return menu metadata and item pricing dictionary."""
    return _read_json("menu.json", {"restaurant_name": "Balu Restaurant", "currency": "INR", "items": {}})


def load_customers() -> List[Dict[str, Any]]:
    """Return list of registered restaurant customers."""
    return _read_json("customers.json", [])


def load_orders() -> List[Dict[str, Any]]:
    """Return list of recorded restaurant orders."""
    return _read_json("orders.json", [])


def save_orders(orders: List[Dict[str, Any]]) -> None:
    """Save the list of restaurant orders to disk."""
    _write_json("orders.json", orders)


def load_knowledge() -> List[str]:
    """Return list of curated restaurant business facts."""
    return _read_json("knowledge.json", [])


def _resolve_menu_key(item_name: str, items: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Match an item name, alias, or substring to a canonical menu key."""
    query = re.sub(r"\s+", " ", item_name.lower().strip())
    if not query:
        return None
    if query in items:
        return query

    # Exact alias or display name match
    for key, details in items.items():
        aliases = [a.lower() for a in details.get("aliases", [])]
        display_name = details.get("name", "").lower()
        if query == display_name or query in aliases:
            return key

    # Partial substring match (e.g. "hyderabadi chicken biryani" -> "biryani")
    for key, details in items.items():
        display_name = details.get("name", "").lower()
        aliases = [a.lower() for a in details.get("aliases", [])]
        if query in display_name or key.replace("_", " ") in query or any(query in a or a in query for a in aliases):
            return key

    return None


def _next_order_id(orders: List[Dict[str, Any]]) -> str:
    """Generate the next sequential ORD### ID."""
    max_num = 0
    for order in orders:
        match = re.match(r"^ORD(\d+)$", str(order.get("id", "")).upper())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"ORD{max_num + 1:03d}"


@tool
def get_full_menu(category: str = "", diet: str = "") -> str:
    """List Balu Restaurant's live menu with categories, Veg/Non-Veg tags, prices, prep times,
    spice options, allergens, and dish descriptions.

    Use whenever a customer asks what dishes are available, wants recommendations,
    or asks about veg/non-veg options, allergens, or categories.

    Args:
        category: Optional category filter (e.g. Biryani, Curries, Starters, Breads, Combos, Desserts, Beverages).
        diet: Optional dietary filter ('Veg' or 'Non-Veg').
    """
    menu = load_menu()
    items = menu.get("items", {})
    if not items:
        return "Menu is currently empty."

    cat_filter = category.lower().strip()
    diet_filter = diet.lower().strip()

    lines: List[str] = []
    for key, details in items.items():
        if not details.get("available", True):
            continue
        item_cat = str(details.get("category", "")).lower()
        item_diet = str(details.get("diet", "")).lower()
        if cat_filter and cat_filter not in item_cat:
            continue
        if diet_filter:
            if diet_filter == "veg" and "non-veg" in item_diet:
                continue
            if diet_filter in {"non-veg", "nonveg"} and "non-veg" not in item_diet:
                continue

        allergens = ", ".join(details.get("allergens", [])) or "None listed"
        lines.append(
            f"- [{details.get('category', 'Dish')}] {details.get('name', key)} (key: {key}) | "
            f"{details.get('diet', '')} | Rs. {float(details.get('price', 0)):.2f} | "
            f"Prep: ~{details.get('prep_time_mins', 15)} mins | Allergens: {allergens} — "
            f"{details.get('description', '')}"
        )

    if not lines:
        return f"No menu items matched category='{category}', diet='{diet}'."
    return "Balu Restaurant Menu:\n" + "\n".join(lines)


@tool
def get_price(item_name: str, quantity: int = 1) -> str:
    """Look up Balu Restaurant's exact configured price, prep time, and allergens for a dish.

    Alcoholic beverages are not served at Balu Restaurant.

    Args:
        item_name: Dish name such as biryani, mutton_biryani, veg_biryani, paneer, butter_chicken, naan, lassi, etc.
        quantity: Number of portions/items (must be at least 1).
    """
    if quantity < 1:
        return "Quantity must be at least 1."

    menu = load_menu()
    items = menu.get("items", {})
    key = _resolve_menu_key(item_name, items)
    if not key:
        available = ", ".join(items.keys()) if items else "none"
        return f"Price not found for '{item_name}'. Available menu items: {available}."

    details = items[key]
    unit_price = float(details.get("price", 0))
    if unit_price <= 0:
        return f"No price is configured for {key} yet."

    total = unit_price * quantity
    display_name = details.get("name", key)
    prep = details.get("prep_time_mins", 15)
    diet = details.get("diet", "")
    return (
        f"{quantity} x {display_name} ({key}): Rs. {total:.2f} "
        f"(Rs. {unit_price:.2f} each | {diet} | Prep: ~{prep} mins)"
    )


@tool
def calculate_bill(items_text: str) -> str:
    """Calculate an accurate itemized bill and total prep time for multiple dishes.

    Args:
        items_text: Comma-separated items with quantities, e.g. "2 biryani, 4 naan, 1 paneer, 2 lassi".
    """
    menu = load_menu()
    menu_items = menu.get("items", {})
    parts = [part.strip() for part in items_text.split(",") if part.strip()]
    if not parts:
        return "Please specify at least one dish and quantity, e.g. '2 biryani, 3 naan'."

    lines: List[str] = []
    unmatched: List[str] = []
    grand_total = 0.0
    max_prep = 0

    for part in parts:
        match = re.match(r"^(\d+)\s*(?:x\s*)?(.+)$", part, re.IGNORECASE)
        if match:
            qty = int(match.group(1))
            dish_query = match.group(2).strip()
        else:
            qty = 1
            dish_query = part

        if qty < 1:
            qty = 1

        key = _resolve_menu_key(dish_query, menu_items)
        if not key:
            unmatched.append(part)
            continue

        details = menu_items[key]
        unit_price = float(details.get("price", 0))
        subtotal = unit_price * qty
        grand_total += subtotal
        max_prep = max(max_prep, int(details.get("prep_time_mins", 15)))
        lines.append(f"- {qty} x {details.get('name', key)}: Rs. {subtotal:.2f}")

    if not lines:
        return f"Could not match any menu items from '{items_text}'. Use get_full_menu to view available dishes."

    summary = "\n".join(lines) + f"\nTotal Bill: Rs. {grand_total:.2f} | Estimated Kitchen Time: ~{max_prep} mins"
    if unmatched:
        summary += f"\nUnrecognized items (not billed): {', '.join(unmatched)}"
    return summary


@tool
def find_customer(search_text: str) -> str:
    """Find an existing Balu Restaurant customer by name, phone number, or customer ID.

    Args:
        search_text: Customer name, phone number, or ID to search for.
    """
    q = search_text.lower().strip()
    if not q:
        return "Please provide a customer name, phone number, or ID."

    customers = load_customers()
    matches = [
        c for c in customers
        if q in str(c.get("id", "")).lower()
        or q in str(c.get("customer_code", "")).lower()
        or q in str(c.get("name", "")).lower()
        or q in str(c.get("phone", "")).lower()
    ]
    if not matches:
        return "No matching customer found."
    return json.dumps(matches[:10], ensure_ascii=False)


@tool
def check_order_status(query: str) -> str:
    """Check the live preparation/delivery status of an order by Order ID, Table Number,
    Customer ID, or Customer Name.

    Args:
        query: Order ID (e.g. ORD001), table (e.g. Table 3), customer ID (e.g. C001), or customer name.
    """
    q = query.lower().strip()
    if not q:
        return "Please provide an Order ID, Table Number, or Customer Name to check."

    orders = load_orders()
    matches = [
        o for o in orders
        if q in str(o.get("id", "")).lower()
        or q in str(o.get("customer_id", "")).lower()
        or q in str(o.get("customer_name", "")).lower()
        or q in str(o.get("table_number", "")).lower()
    ]
    if not matches:
        return f"No orders found matching '{query}'."

    lines = []
    for o in matches[-5:]:
        lines.append(
            f"- Order {o.get('id')} ({o.get('table_number', 'Takeaway')}, {o.get('customer_name', o.get('customer_id'))}): "
            f"{o.get('quantity', 1)} x {o.get('item_name')} | Status: {o.get('status')} | "
            f"Spice: {o.get('spice_level', 'Medium')} | Total: Rs. {float(o.get('price', 0)):.2f}"
        )
    return "\n".join(lines)


@tool
def place_table_order(
    item_name: str,
    quantity: int = 1,
    table_number: str = "Takeaway",
    customer_name: str = "Walk-in Guest",
    customer_id: str = "WALKIN",
    spice_level: str = "Medium",
    special_instructions: str = "Standard preparation",
) -> str:
    """Place a dine-in table order, takeaway, or delivery order directly to the kitchen.

    Automatically looks up exact menu pricing, generates the next Order ID,
    records today's date, and saves the order to data/orders.json.
    Use after the guest confirms their dishes, quantity, spice level, and table/takeaway option.

    Args:
        item_name: Dish name or comma-separated dishes? Single dish key/name from menu.json.
        quantity: Number of portions/items (default 1).
        table_number: Table number (e.g. 'Table 4') or 'Takeaway' / 'Delivery'.
        customer_name: Guest's name (default 'Walk-in Guest').
        customer_id: Existing customer ID if known, otherwise 'WALKIN'.
        spice_level: Mild, Medium, or Spicy.
        special_instructions: Allergies or preparation preferences.
    """
    if quantity < 1:
        return "Quantity must be at least 1."

    menu = load_menu()
    items = menu.get("items", {})
    key = _resolve_menu_key(item_name, items)
    if not key:
        available = ", ".join(items.keys())
        return f"Cannot place order: '{item_name}' is not on the menu. Available items: {available}."

    details = items[key]
    unit_price = float(details.get("price", 0))
    total_price = unit_price * quantity
    prep_mins = int(details.get("prep_time_mins", 15))
    today = date.today().isoformat()

    orders = load_orders()
    new_id = _next_order_id(orders)

    record = RestaurantOrder(
        id=new_id,
        customer_id=customer_id or "WALKIN",
        customer_name=customer_name or "Walk-in Guest",
        table_number=table_number or "Takeaway",
        item_name=key,
        quantity=quantity,
        order_date=today,
        delivery_date=today,
        status="Preparing",
        price=total_price,
        advance=0.0,
        spice_level=spice_level or "Medium",
        special_instructions=special_instructions or "Standard preparation",
        notes=f"Placed via AI Waiter ({details.get('name', key)})",
    )
    orders.append(record.model_dump())
    save_orders(orders)

    return (
        f"Order confirmed! Ticket {record.id} sent to the kitchen for {record.table_number} "
        f"({record.customer_name}): {record.quantity} x {details.get('name', key)} "
        f"[{record.spice_level} spice, {record.special_instructions}]. "
        f"Total: Rs. {record.price:.2f}. Estimated ready time: ~{prep_mins} mins."
    )


@tool
def log_order(
    id: str,
    customer_id: str,
    item_name: str,
    order_date: str,
    delivery_date: str,
    special_instructions: str,
    price: float,
    quantity: int = 1,
    advance: float = 0.0,
    spice_level: str = "",
    notes: str = "",
) -> str:
    """Validate and save a confirmed Balu Restaurant order with explicit ID and dates.

    Args:
        id: Unique order ID (e.g. ORD002).
        customer_id: Existing customer ID (e.g. C001).
        item_name: Dish or item being ordered.
        order_date: Order date in YYYY-MM-DD format.
        delivery_date: Delivery or reservation date in YYYY-MM-DD format.
        special_instructions: Confirmed dietary or preparation instructions.
        price: Agreed total price in INR.
        quantity: Number of portions/items.
        advance: Advance payment received, if any.
        spice_level: Spice level (Mild, Medium, Spicy).
        notes: Additional notes.
    """
    try:
        orders = load_orders()
        if any(str(existing.get("id", "")).lower() == id.lower() for existing in orders):
            return f"Order ID '{id}' already exists. Please use a unique order ID."

        record = RestaurantOrder(
            id=id,
            customer_id=customer_id,
            item_name=item_name,
            quantity=quantity,
            order_date=order_date,
            delivery_date=delivery_date,
            price=price,
            advance=advance,
            spice_level=spice_level or "Medium",
            special_instructions=special_instructions,
            notes=notes,
        )
        orders.append(record.model_dump())
        save_orders(orders)
        return f"Order {record.id} saved successfully for customer {record.customer_id}."
    except Exception as exc:
        return f"Order was not saved: {exc}"


@tool
def search_business_knowledge(question: str, top_k: int = 5) -> str:
    """Search Balu Restaurant's curated knowledge base for opening hours, prep times,
    allergies, Jain/dietary options, spice levels, alcohol-free policy, payments, Wi-Fi,
    reservations, delivery, and catering services.

    Args:
        question: Customer or staff question about the restaurant.
        top_k: Maximum number of relevant facts to return.
    """
    facts = load_knowledge()
    if not facts:
        return "No restaurant knowledge base entries are currently available."

    stop_words = {
        "what", "when", "where", "which", "does", "have", "with", "your", "this",
        "that", "about", "for", "are", "you", "can", "the", "and", "how", "any",
    }
    raw_tokens = [
        word.strip("?.,!\"'").lower()
        for word in question.split()
        if len(word.strip("?.,!\"'")) > 2
    ]
    tokens = {t for t in raw_tokens if t not in stop_words}

    # Add lightweight synonym expansion so waiter queries hit relevant policies accurately
    synonym_map: List[Tuple[set[str], set[str]]] = [
        ({"open", "close", "closing", "hours", "timing", "timings", "time"}, {"11:00", "daily", "kitchen"}),
        ({"alcohol", "beer", "wine", "bar", "drinks", "drink", "beverage", "beverages"}, {"alcohol-free", "lassi", "chai"}),
        ({"pay", "payment", "upi", "gpay", "card", "cash"}, {"payment", "upi", "cash", "cards"}),
        ({"wifi", "wi-fi", "internet"}, {"wi-fi", "dining"}),
        ({"allergy", "allergies", "allergic", "nuts", "peanut", "dairy", "gluten", "jain", "vegan"}, {"allergen", "jain", "allergies"}),
        ({"wait", "long", "ready", "prep", "preparation", "fast", "minutes"}, {"preparation", "mins", "biryanis"}),
        ({"reserve", "reservation", "book", "table", "party", "birthday"}, {"reservations", "catering", "guests"}),
    ]
    expanded_tokens = set(tokens)
    for triggers, additions in synonym_map:
        if tokens & triggers:
            expanded_tokens |= additions

    scored: List[tuple[int, str]] = []
    for fact in facts:
        lower_fact = fact.lower()
        score = sum(1 for token in expanded_tokens if token in lower_fact)
        if score > 0:
            scored.append((score, fact))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return "No relevant restaurant information was found."

    return "\n".join(f"- {fact}" for _, fact in scored[:top_k])


FAQ_TOOLS = [get_full_menu, get_price, calculate_bill, check_order_status, find_customer, search_business_knowledge]
ORDER_TOOLS = [get_full_menu, get_price, calculate_bill, check_order_status, find_customer, place_table_order, log_order]
ALL_TOOLS = [
    get_full_menu,
    get_price,
    calculate_bill,
    check_order_status,
    find_customer,
    place_table_order,
    log_order,
    search_business_knowledge,
]
