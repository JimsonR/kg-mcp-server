"""
Step 3 — Natural-Language → Cypher Query Agent
================================================
Ask financial questions in plain English; Mistral generates Cypher,
which runs against the Neo4j Knowledge Graph.

Usage:
    python query_kg.py                  # interactive REPL
    python query_kg.py --test           # run built-in test queries
    python query_kg.py -q "question"    # single question
"""

import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

import re
import sys
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase
from mistralai import Mistral

# ─── Configuration ───────────────────────────────────────────────────────────

load_dotenv()

USE_AURA = os.getenv("USE_AURA", "false").lower() == "true"
if USE_AURA:
    NEO4J_URI = os.getenv("NEO4J_URI", "neo4j+s://4df39a19.databases.neo4j.io")
    NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
else:
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "kg_password"

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL = "mistral-small-latest"

# ─── Graph Schema (injected into system prompt) ─────────────────────────────

GRAPH_SCHEMA = """
## Neo4j Graph Schema

### Node Labels and Properties

1. **Company**
   - ticker (STRING, unique) — stock ticker symbol, e.g. "AAPL"
   - name (STRING) — full company name, e.g. "APPLE INC"
   - alt_tickers (STRING) — semicolon-separated alternate tickers

2. **Statement**
   - company_ticker (STRING) — matches Company.ticker
   - type (STRING) — one of: "Income Statement", "Balance Sheet", "Cash Flow"
   - period (STRING) — e.g. "2016 Q4"
   - year (INTEGER) — e.g. 2016
   - quarter (INTEGER) — e.g. 4

3. **LineItem**
   - company_ticker (STRING)
   - statement_type (STRING) — same values as Statement.type
   - period (STRING) — e.g. "2016 Q4"
   - normalized_name (STRING) — one of:
     * Balance Sheet: "assets", "total_liabilities_and_equity", "cash_and_equivalents", "total_equity"
     * Income Statement: "revenue", "gross_profit", "operating_income", "pretax_income", "net_income"
     * Cash Flow: "cash_flow_change"
   - amount (FLOAT) — the financial value in the unit currency
   - unit (STRING) — usually "US Dollar"

### Relationships

- (:Company)-[:FILED]->(:Statement)
- (:Statement)-[:HAS_ITEM]->(:LineItem)

### Data Coverage
- ~2,124 companies (NASDAQ)
- Quarters: 2014 Q1 through 2016 Q4 (12 periods)
- Period format is always "YYYY QN", e.g. "2015 Q3"
"""

# ─── Few-Shot Examples ───────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = [
    {
        "question": "What was Apple's revenue in 2016 Q4?",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE c.ticker = 'AAPL' AND s.period = '2016 Q4' AND li.normalized_name = 'revenue'
RETURN c.name AS company, li.amount AS revenue, li.unit AS unit"""
    },
    {
        "question": "Which 5 companies had the highest net income in 2015 Q4?",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE s.period = '2015 Q4' AND li.normalized_name = 'net_income'
RETURN c.ticker AS ticker, c.name AS company, li.amount AS net_income
ORDER BY li.amount DESC LIMIT 5"""
    },
    {
        "question": "Show all balance sheet items for Amazon in 2016 Q1",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE c.ticker = 'AMZN' AND s.period = '2016 Q1' AND s.type = 'Balance Sheet'
RETURN li.normalized_name AS metric, li.amount AS amount, li.unit AS unit
ORDER BY li.normalized_name"""
    },
    {
        "question": "Compare AAPL vs AMZN revenue across all periods",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE c.ticker IN ['AAPL', 'AMZN'] AND li.normalized_name = 'revenue'
RETURN c.ticker AS ticker, s.period AS period, li.amount AS revenue
ORDER BY s.period, c.ticker"""
    },
    {
        "question": "Which companies had negative operating income in 2016 Q4?",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE s.period = '2016 Q4' AND li.normalized_name = 'operating_income' AND li.amount < 0
RETURN c.ticker AS ticker, c.name AS company, li.amount AS operating_income
ORDER BY li.amount ASC LIMIT 10"""
    },
    {
        "question": "What is the total assets of Microsoft?",
        "cypher": """MATCH (c:Company)-[:FILED]->(s:Statement)-[:HAS_ITEM]->(li:LineItem)
WHERE c.ticker = 'MSFT' AND li.normalized_name = 'assets'
RETURN c.name AS company, s.period AS period, li.amount AS total_assets
ORDER BY s.period"""
    },
]

# ─── System Prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = f"""You are a Cypher query generator for a financial Knowledge Graph in Neo4j.

{GRAPH_SCHEMA}

## Rules
1. ONLY generate READ queries (MATCH/RETURN). Never generate CREATE, MERGE, SET, DELETE, or DETACH.
2. Always return meaningful column aliases using AS.
3. Use the exact normalized_name values listed above — never invent new ones.
4. Company tickers are UPPERCASE (e.g. 'AAPL', not 'aapl').
5. Periods are formatted as "YYYY QN" (e.g. "2016 Q4").
6. When the user mentions a company by name, try to use the ticker. Common examples:
   - Apple → AAPL, Amazon → AMZN, Google/Alphabet → GOOG, Microsoft → MSFT,
   - Costco → COST, Tesla → TSLA, Netflix → NFLX, Intel → INTC
   If you're unsure of the ticker, use a case-insensitive CONTAINS match on c.name.
7. For "revenue" questions, use normalized_name = 'revenue'.
8. For "profit" questions, use 'gross_profit' or 'net_income' depending on context.
9. Always LIMIT results to at most 25 unless the user asks for all.
10. Return ONLY the Cypher query inside a ```cypher code block. No explanations before or after.

## Examples
"""

def build_system_prompt():
    """Build the full system prompt with few-shot examples."""
    examples = ""
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        examples += f"\n### Example {i}\n"
        examples += f"**Question:** {ex['question']}\n"
        examples += f"```cypher\n{ex['cypher']}\n```\n"
    return SYSTEM_PROMPT + examples


# ─── Cypher Extraction ───────────────────────────────────────────────────────

def extract_cypher(response_text: str) -> str:
    """Extract Cypher query from LLM response (inside ```cypher blocks)."""
    # Try to find ```cypher ... ``` block
    pattern = r"```(?:cypher)?\s*\n?(.*?)```"
    match = re.search(pattern, response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: return the whole response stripped
    return response_text.strip()


def is_safe_query(cypher: str) -> bool:
    """Check that the query is read-only."""
    dangerous = ["CREATE", "MERGE", "SET ", "DELETE", "DETACH", "REMOVE", "DROP", "CALL {"]
    upper = cypher.upper()
    for keyword in dangerous:
        if keyword in upper:
            return False
    return True


# ─── LLM Query ──────────────────────────────────────────────────────────────

def generate_cypher(client: Mistral, question: str) -> str:
    """Send question to Mistral and get Cypher query."""
    system_prompt = build_system_prompt()

    response = client.chat.complete(
        model=MISTRAL_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=512,
    )

    raw = response.choices[0].message.content
    return extract_cypher(raw)


# ─── Neo4j Execution ────────────────────────────────────────────────────────

def run_cypher(driver, cypher: str) -> list[dict]:
    """Execute a Cypher query and return results as list of dicts."""
    with driver.session() as session:
        result = session.run(cypher)
        return [dict(record) for record in result]


def format_results(results: list[dict]) -> str:
    """Format query results as a readable table."""
    if not results:
        return "  (no results)"

    keys = list(results[0].keys())

    # Calculate column widths
    widths = {}
    for key in keys:
        values = [str(r.get(key, "")) for r in results]
        widths[key] = max(len(key), max(len(v) for v in values))

    # Header
    header = " | ".join(key.ljust(widths[key]) for key in keys)
    separator = "-+-".join("-" * widths[key] for key in keys)

    # Rows
    rows = []
    for r in results:
        row = " | ".join(str(r.get(key, "")).ljust(widths[key]) for key in keys)
        rows.append(row)

    return f"  {header}\n  {separator}\n" + "\n".join(f"  {row}" for row in rows)


# ─── Test Queries ────────────────────────────────────────────────────────────

TEST_QUERIES = [
    "What was Apple's revenue in 2016 Q4?",
    "Top 3 companies by total assets in 2016 Q4",
    "What was AAON's net income in 2015 Q4?",
]


def run_tests(client: Mistral, driver):
    """Run built-in test queries."""
    print("\n" + "=" * 70)
    print("  RUNNING TEST QUERIES")
    print("=" * 70)

    for i, question in enumerate(TEST_QUERIES, 1):
        print(f"\n{'─' * 70}")
        print(f"  Test {i}: {question}")
        print(f"{'─' * 70}")

        try:
            cypher = generate_cypher(client, question)
            print(f"\n  Generated Cypher:\n  {cypher}\n")

            if not is_safe_query(cypher):
                print("  ⚠ BLOCKED — query contains write operations")
                continue

            results = run_cypher(driver, cypher)
            print(format_results(results))
        except Exception as e:
            print(f"  ✗ Error: {e}")

    print(f"\n{'=' * 70}")


# ─── Interactive REPL ────────────────────────────────────────────────────────

def repl(client: Mistral, driver):
    """Interactive question → Cypher → results loop."""
    print("\n" + "=" * 70)
    print("  💰 FINANCIAL KG QUERY AGENT (Mistral + Neo4j)")
    print("  Type a question in plain English. Type 'quit' to exit.")
    print("  Type 'test' to run built-in test queries.")
    print("=" * 70)

    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if question.lower() == "test":
            run_tests(client, driver)
            continue

        try:
            # Generate Cypher
            cypher = generate_cypher(client, question)
            print(f"\n  📝 Cypher:\n  {cypher}\n")

            # Safety check
            if not is_safe_query(cypher):
                print("  ⚠ BLOCKED — query contains write operations. Only read queries allowed.")
                continue

            # Execute
            results = run_cypher(driver, cypher)
            print(f"  📊 Results ({len(results)} rows):\n")
            print(format_results(results))

        except Exception as e:
            print(f"  ✗ Error: {e}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Financial KG Query Agent")
    parser.add_argument("--test", action="store_true", help="Run test queries")
    parser.add_argument("-q", "--question", type=str, help="Single question (non-interactive)")
    args = parser.parse_args()

    if not MISTRAL_API_KEY:
        print("ERROR: MISTRAL_API_KEY not found in .env file", file=sys.stderr)
        sys.exit(1)

    # Connect
    client = Mistral(api_key=MISTRAL_API_KEY)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # Verify Neo4j
    with driver.session() as session:
        session.run("RETURN 1")
    print("  ✓ Connected to Neo4j")

    if args.test:
        run_tests(client, driver)
    elif args.question:
        cypher = generate_cypher(client, args.question)
        print(f"\n  Cypher:\n  {cypher}\n")
        if is_safe_query(cypher):
            results = run_cypher(driver, cypher)
            print(format_results(results))
        else:
            print("  ⚠ BLOCKED — write query")
    else:
        repl(client, driver)

    driver.close()


if __name__ == "__main__":
    main()
