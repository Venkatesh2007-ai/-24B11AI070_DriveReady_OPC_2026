"""Unit tests for Balu Restaurant waiter tools and data persistence."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

DAY7_DIR = Path(__file__).resolve().parents[1]
if str(DAY7_DIR) not in sys.path:
    sys.path.insert(0, str(DAY7_DIR))

import tools


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy data/*.json into a temporary directory so tests never mutate repo data."""
    source_data = DAY7_DIR / "data"
    target_data = tmp_path / "data"
    shutil.copytree(source_data, target_data)
    monkeypatch.setattr(tools, "DATA_DIR", target_data)
    return target_data


def test_get_full_menu_and_filters(isolated_data_dir: Path) -> None:
    full = tools.get_full_menu.invoke({})
    assert "Hyderabadi Chicken Dum Biryani" in full
    assert "Butter / Garlic Naan" in full

    veg_only = tools.get_full_menu.invoke({"diet": "Veg"})
    assert "Paneer Butter Masala" in veg_only
    assert "Hyderabadi Chicken Dum Biryani" not in veg_only

    curries = tools.get_full_menu.invoke({"category": "Curries"})
    assert "Paneer Butter Masala" in curries
    assert "Hyderabadi Chicken Dum Biryani" not in curries


def test_get_price_valid_item_and_alias(isolated_data_dir: Path) -> None:
    res = tools.get_price.invoke({"item_name": "biryani", "quantity": 2})
    assert "600.00" in res
    assert "Hyderabadi Chicken Dum Biryani" in res

    alias_res = tools.get_price.invoke({"item_name": "chicken biryani", "quantity": 1})
    assert "300.00" in alias_res

    naan_res = tools.get_price.invoke({"item_name": "garlic naan", "quantity": 3})
    assert "150.00" in naan_res


def test_calculate_bill_multiple_dishes(isolated_data_dir: Path) -> None:
    bill = tools.calculate_bill.invoke({"items_text": "2 biryani, 3 naan, 1 lassi"})
    assert "600.00" in bill
    assert "150.00" in bill
    assert "90.00" in bill
    assert "Total Bill: Rs. 840.00" in bill
    assert "Estimated Kitchen Time: ~20 mins" in bill


def test_get_price_invalid_quantity_or_unknown_item(isolated_data_dir: Path) -> None:
    assert "at least 1" in tools.get_price.invoke({"item_name": "biryani", "quantity": 0})
    unknown_res = tools.get_price.invoke({"item_name": "pizza", "quantity": 1})
    assert "Price not found" in unknown_res


def test_find_customer_and_check_order_status(isolated_data_dir: Path) -> None:
    by_id = json.loads(tools.find_customer.invoke({"search_text": "C001"}))
    assert len(by_id) == 1
    assert by_id[0]["name"] == "Ravi Kumar"

    status = tools.check_order_status.invoke({"query": "ORD001"})
    assert "ORD001" in status
    assert "Table 3" in status
    assert "Preparing" in status

    missing = tools.find_customer.invoke({"search_text": "NonExistentPerson"})
    assert "No matching customer found" in missing


def test_place_table_order_auto_generates_ticket(isolated_data_dir: Path) -> None:
    expected_id = tools._next_order_id(tools.load_orders())
    confirmation = tools.place_table_order.invoke({
        "item_name": "paneer",
        "quantity": 2,
        "table_number": "Table 4",
        "customer_name": "Geethika",
        "spice_level": "Mild",
        "special_instructions": "Less oil",
    })
    assert expected_id in confirmation
    assert "Table 4" in confirmation
    assert "Rs. 500.00" in confirmation

    orders = tools.load_orders()
    assert any(o["id"] == expected_id and o["table_number"] == "Table 4" for o in orders)


def test_log_order_persists_and_blocks_duplicate_ids(isolated_data_dir: Path) -> None:
    msg = tools.log_order.invoke({
        "id": "ORD999",
        "customer_id": "C002",
        "item_name": "paneer",
        "quantity": 2,
        "order_date": "2026-12-02",
        "delivery_date": "2026-12-03",
        "special_instructions": "Mild spice, no onion",
        "price": 500.0,
        "advance": 100.0,
        "spice_level": "Mild",
    })
    assert "saved successfully" in msg

    saved_orders = tools.load_orders()
    assert any(order["id"] == "ORD999" for order in saved_orders)

    dup_msg = tools.log_order.invoke({
        "id": "ORD999",
        "customer_id": "C002",
        "item_name": "paneer",
        "order_date": "2026-12-02",
        "delivery_date": "2026-12-03",
        "special_instructions": "Mild spice",
        "price": 500.0,
    })
    assert "already exists" in dup_msg


def test_search_business_knowledge(isolated_data_dir: Path) -> None:
    result = tools.search_business_knowledge.invoke({"question": "What are your opening hours and Wi-Fi?"})
    assert "11:00 AM" in result
    assert "Wi-Fi" in result

    no_match = tools.search_business_knowledge.invoke({"question": "xyzzynonexistent"})
    assert "No relevant restaurant information" in no_match
