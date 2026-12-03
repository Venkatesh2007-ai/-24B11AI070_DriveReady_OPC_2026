"""Unit and multi-turn workflow tests for Balu Restaurant AI Waiter LangGraph routing."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

DAY7_DIR = Path(__file__).resolve().parents[1]
if str(DAY7_DIR) not in sys.path:
    sys.path.insert(0, str(DAY7_DIR))

import graph


class StubAgent:
    """Deterministic stub agent for offline LangGraph workflow testing."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def invoke(self, payload: dict) -> dict:
        self.calls.append(payload)
        return {"messages": [SimpleNamespace(content=self.reply)]}


def test_classify_intent_rules_fixes_substring_bugs() -> None:
    # Regression: "hi" inside "chicken" or "this" must NOT trigger greeting ("other")
    assert graph.classify_intent_rules("Do you have chicken biryani?") == "faq"
    assert graph.classify_intent_rules("Hi, what is on the menu?") == "faq"
    assert graph.classify_intent_rules("What is the status of order ORD001?") == "faq"
    assert graph.classify_intent_rules("Hello, good morning!") == "other"
    assert graph.classify_intent_rules("Thanks, bye!") == "other"
    assert graph.classify_intent_rules("I want to order 2 chicken biryanis.") == "order"
    assert graph.classify_intent_rules("Can I reserve a table for 4?") == "order"
    assert graph.classify_intent_rules("I'll take 1 paneer and 2 naans") == "order"
    assert graph.classify_intent_rules("Yes, confirm", previous_intent="order") == "order"


def test_graph_routes_and_preserves_multi_turn_history() -> None:
    faq_stub = StubAgent("Chicken Dum Biryani is Rs. 300.00 (prep ~20 mins).")
    order_stub = StubAgent("Order confirmed for Table 4!")
    compiled = graph.build_graph(faq_agent=faq_stub, order_agent=order_stub)

    # Turn 1 (FAQ)
    faq_out = graph.run_query("Hi, how much is chicken biryani?", thread_id="table_4", graph=compiled)
    assert faq_out["intent"] == "faq"
    assert "300.00" in faq_out["reply"]
    assert len(faq_stub.calls) == 1

    # Turn 2 (Order on same thread_id should carry Turn 1 context into order_stub!)
    order_out = graph.run_query("I'll take 2 of those for Table 4", thread_id="table_4", graph=compiled)
    assert order_out["intent"] == "order"
    assert len(order_stub.calls) == 1
    passed_messages = order_stub.calls[0]["messages"]
    assert len(passed_messages) == 3  # Turn 1 user + Turn 1 assistant + Turn 2 user
    assert "chicken biryani" in passed_messages[0]["content"].lower()

    # Turn 3 (Short confirmation on same thread stays in 'order')
    confirm_out = graph.run_query("Yes, medium spice", thread_id="table_4", graph=compiled)
    assert confirm_out["intent"] == "order"
    assert len(order_stub.calls) == 2

    # Separate thread greeting
    other_out = graph.run_query("Hello!", thread_id="guest_new", graph=compiled)
    assert other_out["intent"] == "other"
    assert "Waiter" in other_out["reply"]
