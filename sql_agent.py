"""
Step 5 — Scalable Text-to-SQL Agent with Schema Graph
=====================================================
Uses a Neo4j "Schema Graph" to find relevant tables before asking Mistral to write SQL.
Scales to hundreds of tables by reducing context window usage.

Usage:
    python sql_agent.py                  # Interactive REPL
    python sql_agent.py --test           # Run test queries
"""

import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

import re
import sys
import argparse
import mysql.connector
from neo4j import GraphDatabase
from mistralai import Mistral
from dotenv import load_dotenv

load_dotenv()

# Config
USE_REMOTE_SQL = os.getenv("USE_REMOTE_SQL", "false").lower() == "true"

if USE_REMOTE_SQL:
    MYSQL_HOST = os.getenv("REMOTE_MYSQL_HOST", "mysql-service-1-project229.d.aivencloud.com")
    MYSQL_PORT = int(os.getenv("REMOTE_MYSQL_PORT", 25609))
    MYSQL_USER = os.getenv("REMOTE_MYSQL_USER", "avnadmin")
    MYSQL_PASSWORD = os.getenv("REMOTE_MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("REMOTE_MYSQL_DATABASE", "defaultdb")
else:
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "financial_kg")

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

# ─── 1. Schema Retrieval (The "RAG" Part) ───────────────────────────────────

def get_relevant_tables(search_terms: list[str]) -> list[str]:
    """
    Find relevant tables using Graph Shortest Path.
    1. Match nodes (Tables/Columns/Values) matching the search_terms.
    2. If multiple distinct tables are found, find the shortest path between them 
       via FOREIGN_KEY_TO relationships to identify join tables.
    3. Return all tables in the path.
    """
    if not search_terms:
        return []

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    # 1. Identify start/end nodes based on terms
    # We look for any SqlTable, SqlColumn, or SqlValue that matches the terms.
    # formatting for Cypher list
    # terms_clean = [t.lower() for t in search_terms]
    
    query_match = """
    UNWIND $terms AS term
    MATCH (n) WHERE (n:SqlTable OR n:SqlColumn OR n:SqlValue)
    AND (toLower(n.name) CONTAINS toLower(term) OR toLower(n.val) CONTAINS toLower(term))
    
    // Resolve to the hosting Table
    WITH term, n
    MATCH (t:SqlTable)
    WHERE t = n OR (n)-[:HAS_COLUMN|IN_COLUMN*]->(t)
    RETURN DISTINCT t.name AS table_name
    """
    
    relevant_tables = set()
    
    with driver.session() as session:
        result = session.run(query_match, terms=search_terms)
        initial_tables = [r["table_name"] for r in result]
        relevant_tables.update(initial_tables)
    
    # 2. Pathfinding (Auto-Join)
    # If we found > 1 table, we need to connect them.
    # We'll take every pair and find the shortest path.
    # (For small search sets, this is fine. For larger, Minimum Spanning Tree is better).
    
    if len(initial_tables) > 1:
        # Sort to ensure consistent pairs
        sorted_tables = sorted(list(set(initial_tables)))
        
        # We only need to connect "main" entities. 
        # A simple approach: Connect Table 0 to Table 1, Table 1 to Table 2, etc. (Chain)
        # Or All-to-All. Let's do a simple All-to-First (Star) or Chain if logical?
        # Let's do All-Pairs for robustness if < 5 tables, else Chain.
        
        pairs = []
        import itertools
        # Limit to avoid explosion if user provided many terms
        unique_tables = list(set(initial_tables))
        if len(unique_tables) <= 5:
            pairs = list(itertools.combinations(unique_tables, 2))
        else:
            # Just chain them: T1-T2, T2-T3...
            for i in range(len(unique_tables)-1):
                pairs.append((unique_tables[i], unique_tables[i+1]))
        
        with driver.session() as session:
            for t1, t2 in pairs:
                path_query = """
                MATCH (start:SqlTable {name: $t1}), (end:SqlTable {name: $t2})
                MATCH p = shortestPath((start)-[:FOREIGN_KEY_TO*]-(end))
                UNWIND nodes(p) AS node
                RETURN DISTINCT node.name AS table_name
                """
                result = session.run(path_query, t1=t1, t2=t2)
                for r in result:
                    relevant_tables.add(r["table_name"])

    # 3. FK Neighbor Expansion
    # Pull in any table that is directly FK-referenced by (or references) a found table.
    # This ensures tables like `customers` are always included when `orders` is found,
    # even if "customers" was not in the original search_terms.
    with driver.session() as session:
        fk_query = """
        UNWIND $tables AS tname
        MATCH (t:SqlTable {name: tname})-[:FOREIGN_KEY_TO]-(neighbor:SqlTable)
        RETURN DISTINCT neighbor.name AS table_name
        """
        result = session.run(fk_query, tables=list(relevant_tables))
        for r in result:
            relevant_tables.add(r["table_name"])

    driver.close()
    return list(relevant_tables)

def get_table_schema(table_name: str) -> str:
    """Reconstruct CREATE TABLE statement from Neo4j metadata + FK hints."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    schema = ""
    with driver.session() as session:
        # Get columns
        result = session.run("""
            MATCH (t:SqlTable {name: $table})-[:HAS_COLUMN]->(c:SqlColumn)
            RETURN c.name, c.type
        """, table=table_name)
        cols = [f"  {r['c.name']} {r['c.type']}" for r in result]
        
        # Get Foreign Keys (Outgoing)
        fk_result = session.run("""
            MATCH (t:SqlTable {name: $table})-[r:FOREIGN_KEY_TO]->(target:SqlTable)
            RETURN r.from_col, target.name, r.to_col
        """, table=table_name)
        
        fks = []
        for r in fk_result:
            fks.append(f"  -- FOREIGN KEY ({r['r.from_col']}) REFERENCES {r['target.name']}({r['r.to_col']})")
        
        schema = f"CREATE TABLE {table_name} (\n" + ",\n".join(cols)
        if fks:
            schema += ",\n" + "\n".join(fks)
        schema += "\n);"
        
    driver.close()
    return schema

# ─── 2. SQL Generation (LLM) ────────────────────────────────────────────────

def generate_sql(client: Mistral, question: str, descriptors: list[str]) -> str:
    """Prompt Mistral to write SQL given specific table schemas."""
    
    schemas = "\n\n".join(descriptors)
    
    system_prompt = f"""You are a MySQL expert. 
    Given the following database schema, write a SQL query to answer the user's question.
    
    Rules:
    1. Output ONLY the SQL query inside ```sql ... ```.
    2. Use JOINs correctly based on column names.
    3. 'revenue', 'assets', 'net_income' are values in the `normalized_name` column of `line_items`.
    4. Usually you need to join companies -> statements -> line_items.
    
    Schema:
    {schemas}
    """
    
    response = client.chat.complete(
        model=MISTRAL_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
    )
    
    content = response.choices[0].message.content
    match = re.search(r"```(?:sql)?\s*\n?(.*?)```", content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return content.strip()

# ─── 3. Execution ───────────────────────────────────────────────────────────

def run_sql(sql: str):
    try:
        conn = mysql.connector.connect(
            host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER, password=MYSQL_PASSWORD, database=MYSQL_DATABASE
        )
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        results = cursor.fetchall()
        
        # Simple formatting
        print(f"\n  SQL Results ({len(results)} rows):")
        print("  " + " | ".join(columns))
        print("  " + "-" * 40)
        for row in results:
            print("  " + " | ".join(str(x) for x in row))
            
    except mysql.connector.Error as e:
        print(f"  SQL Error: {e}")
    finally:
        if 'conn' in locals() and conn.is_connected():
            cursor.close()
            conn.close()

# ─── Main Logic ─────────────────────────────────────────────────────────────

def process_question(client, question):
    print(f"\n> Question: {question}")
    
    # 0. Extract Entities (Client-side simulation)
    # In the MCP flow, this is done by the Tool User (the Agent).
    # Here in the REPL, we'll ask Mistral to do it to simulate that behavior.
    
    extraction_prompt = f"""
    Extract the key business entities, table names, or specific values from this user question.
    Return them as a comma-separated list.
    Question: "{question}"
    Entities:
    """
    # Quick extraction (simulated)
    # For a real "agentic" feel in REPL, we *could* call Mistral, but let's just use naive split 
    # OR simple regex for the demo if we want to save tokens, 
    # BUT the user asked for "LLM based entity extraction".
    
    resp = client.chat.complete(
        model=MISTRAL_MODEL,
        messages=[{"role": "user", "content": extraction_prompt}]
    )
    terms_str = resp.choices[0].message.content.strip()
    # Simple parsing of "Entity1, Entity2"
    search_terms = [t.strip() for t in terms_str.split(',') if t.strip()]
    print(f"  Extracted Terms: {search_terms}")
    
    # 1. Retrieve Tables (Schema Graph) via Terms
    tables = get_relevant_tables(search_terms)
    
    if not tables:
        print("  No relevant tables found in Schema Graph.")
        return

    print(f"  Identified Tables (Pathfinding): {tables}")
    
    # 2. Get Schemas
    schemas = [get_table_schema(t) for t in tables]
    
    # 3. Generate SQL
    sql = generate_sql(client, question, schemas)
    print(f"  Generated SQL:\n  {sql}")
    
    # 4. Execute
    if "DROP" in sql.upper() or "DELETE" in sql.upper():
        print("  Blocked dangerous query.")
    else:
        run_sql(sql)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    
    client = Mistral(api_key=MISTRAL_API_KEY)
    
    if args.test:
        questions = [
            "What is the revenue for AAON in 2016 Q1?",
            "List all statements filed by ABMD.",
            "Show total assets for AAON in 2016."
        ]
        for q in questions:
            process_question(client, q)
    else:
        print("SQL Agent (Schema Graph Powered). Type 'quit' to exit.")
        while True:
            q = input("\nQuery: ")
            if q.lower() in ['quit', 'exit']: break
            process_question(client, q)

if __name__ == "__main__":
    main()
