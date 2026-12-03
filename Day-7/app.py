"""
Day 7: Balu Restaurant Digital AI Waiter (Streamlit Web UI & CLI Fallback).
Run web UI: streamlit run app.py
Run CLI mode: python app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_CURRENT_DIR = str(Path(__file__).resolve().parent)
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from graph import build_graph, run_query
from tools import load_menu, load_orders

QUICK_PROMPTS = [
    ("📖 Full Menu", "Show me the full menu with prices and veg options."),
    ("🥗 Veg Specials", "What vegetarian dishes and Jain options do you have?"),
    ("🍛 Order Biryani", "I'd like to order 1 Chicken Biryani, medium spice, for Table 4."),
    ("🕒 Order Status", "What is the status of order ORD001?"),
]


def _handle_user_prompt(prompt: str, thread_id: str) -> None:
    """Append a user prompt, invoke the AI waiter graph, and store the reply."""
    import streamlit as st

    st.session_state.messages.append({"role": "user", "content": prompt})
    if st.session_state.restaurant_graph is None:
        reply = "Please configure GROQ_API_KEY or GOOGLE_API_KEY in Day-7/.env to enable live responses."
    else:
        try:
            response = run_query(
                prompt,
                thread_id=thread_id,
                graph=st.session_state.restaurant_graph,
            )
            reply = f"{response['reply']}\n\n_Routed: `{response['intent']}`_"
        except Exception as exc:
            reply = f"Error processing request: {exc}"

    st.session_state.messages.append({"role": "assistant", "content": reply})


def render_streamlit_app() -> None:
    """Render the interactive Streamlit table-side waiter chat app for Balu Restaurant."""
    import streamlit as st

    st.set_page_config(page_title="Balu Restaurant — AI Waiter", page_icon="🍽️", layout="centered")
    st.title("🍽️ Balu Restaurant — AI Waiter")
    st.caption(
        "No need to wait for a server! Ask about dishes, prices, spice levels, allergies, "
        "kitchen prep times, order status, or place your table order right here."
    )

    menu = load_menu()
    items = menu.get("items", {})
    orders = load_orders()

    with st.sidebar:
        st.header("🪑 Table / Session")
        table_choice = st.selectbox(
            "Select Table or Order Mode",
            ["Table 1", "Table 2", "Table 3", "Table 4", "Table 5", "Takeaway", "Delivery"],
            index=3,
        )
        thread_id = table_choice.lower().replace(" ", "_")

        if st.button("🔄 New Guest / Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("restaurant_graph", None)
            st.rerun()

        st.divider()
        st.header("📋 Live Menu")
        categories: dict[str, list[tuple[str, dict]]] = {}
        for key, details in items.items():
            cat = details.get("category", "Other")
            categories.setdefault(cat, []).append((key, details))

        for category, cat_items in categories.items():
            with st.expander(category, expanded=(category in {"Biryani", "Curries"})):
                for _, details in cat_items:
                    diet = "🟢" if "non-veg" not in str(details.get("diet", "")).lower() else "🔴"
                    st.markdown(
                        f"{diet} **{details.get('name')}** — Rs. {float(details.get('price', 0)):.0f} "
                        f"_(~{details.get('prep_time_mins', 15)}m)_"
                    )

        st.divider()
        st.header("🧾 Kitchen Tickets")
        st.metric("Total Orders", len(orders))
        for order in orders[-4:][::-1]:
            st.caption(
                f"**{order.get('id')}** ({order.get('table_number', 'Takeaway')}) • "
                f"{order.get('quantity', 1)}x {order.get('item_name')} — _{order.get('status')}_"
            )

    if "messages" not in st.session_state or not st.session_state.messages:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    f"Namaste! Welcome to **Balu Restaurant** ({table_choice}). I'm **Waiter**, your table-side assistant. "
                    "Ask me anything about our menu, prices, allergens, prep times, or tell me what you'd like to order!"
                ),
            }
        ]

    if "restaurant_graph" not in st.session_state:
        try:
            st.session_state.restaurant_graph = build_graph()
            st.session_state.graph_error = None
        except Exception as exc:
            st.session_state.restaurant_graph = None
            st.session_state.graph_error = str(exc)

    if st.session_state.graph_error:
        st.warning(f"LLM setup notice: {st.session_state.graph_error}")

    # Quick-action waiter buttons
    cols = st.columns(len(QUICK_PROMPTS))
    for col, (label, quick_text) in zip(cols, QUICK_PROMPTS):
        if col.button(label, use_container_width=True):
            _handle_user_prompt(quick_text, thread_id)
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input(f"Ask Waiter ({table_choice})..."):
        _handle_user_prompt(prompt, thread_id)
        st.rerun()


def run_cli() -> None:
    """Run an interactive terminal waiter chat loop for Balu Restaurant."""
    print("=" * 60)
    print("Balu Restaurant — AI Waiter (CLI Mode)")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    compiled_graph = build_graph()
    thread_id = "cli_guest"

    while True:
        try:
            user_input = input("\nGuest: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Thank you for dining with Balu Restaurant!")
            break

        result = run_query(user_input, thread_id=thread_id, graph=compiled_graph)
        print(f"Waiter [{result['intent']}]: {result['reply']}")


def main() -> None:
    """Dispatch to Streamlit UI when launched via `streamlit run`, else CLI."""
    try:
        import streamlit as st

        if st.runtime.exists():
            render_streamlit_app()
            return
    except Exception:
        pass

    run_cli()


if __name__ == "__main__":
    main()
