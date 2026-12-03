# 🍛 Day 7: Modular Balu Restaurant AI Application

## 📌 Overview
Day 7 transitions the **Balu Restaurant** multi-agent LangGraph system from standalone workshop scripts into a clean, modular, testable Python application with structured local JSON persistence (`data/`), separated business tools (`tools.py`), a compiled LangGraph workflow (`graph.py`), an interactive **Streamlit** chat interface + CLI runner (`app.py`), and an automated **pytest** suite (`tests/`).

---

## 📁 Folder Structure

```text
Day-7/
├── data/
│   ├── customers.json      # Customer directory records
│   ├── knowledge.json      # Curated Balu Restaurant RAG facts
│   ├── menu.json           # Menu items, aliases, and base prices
│   └── orders.json         # Persisted customer food orders
├── tests/
│   ├── test_graph.py       # Intent routing and LangGraph execution tests
│   └── test_tools.py       # Pricing, customer lookup, order validation & RAG tests
├── .gitignore
├── README.md
├── app.py                  # Streamlit web UI & CLI entrypoint
├── graph.py                # LangGraph StateGraph & sub-agent orchestration
├── requirements.txt        # Python dependencies
└── tools.py                # Pydantic schemas, JSON persistence & @tool functions
```

---

## 🎯 Key Concepts Covered

1. **Separation of Concerns:**
   - **`tools.py`:** Encapsulates the `RestaurantOrder` Pydantic model, file-backed persistence helpers, and `@tool` functions (`get_price`, `find_customer`, `log_order`, `search_business_knowledge`).
   - **`graph.py`:** Defines `RestaurantState`, intent classification (`order` / `faq` / `other`), specialized `faq_agent` and `order_agent` sub-agents, and `InMemorySaver` checkpointing.
   - **`app.py`:** Serves a Streamlit chat app with menu sidebar and session controls, plus a CLI fallback (`python app.py`).

2. **Local JSON Data Store (`data/`):**
   - Replaces Colab-only Google Sheets dependencies with clean local JSON datasets so the application and tests run reliably offline and locally.

3. **Automated Testing (`tests/`):**
   - Unit and integration tests using `pytest` and `monkeypatch` to verify tool behavior, schema validation, duplicate order protection, intent routing, and graph node transitions without requiring live API calls.

---

## 🚀 How to Run

1. **Install dependencies:**
   ```bash
   pip install -r Day-7/requirements.txt
   ```

2. **Configure API Key in `.env`:**
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   # or
   GOOGLE_API_KEY=your_google_api_key_here
   ```

3. **Run the Streamlit Web App:**
   ```bash
   streamlit run Day-7/app.py
   ```

4. **Run in CLI Mode:**
   ```bash
   python Day-7/app.py
   ```

5. **Run Automated Tests:**
   ```bash
   pytest Day-7/tests -v
   ```
