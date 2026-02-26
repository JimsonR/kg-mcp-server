"""
Step 6 — Financial Knowledge Graph MCP Server (Granular Tools)
==============================================================
Exposes granular tools to let the MCP Client (Agent) control the SQL flow:
Retrieval -> Generation -> Execution.
SQL IS THE PREFERRED METHOD FOR GENERAL REPORTING.
"""

from mcp.server.fastmcp import FastMCP
from mistralai import Mistral
import os
import sys
import logging
from dotenv import load_dotenv

# Import our agents
import query_kg
import sql_agent

# Configure logging to stderr
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("mcp_server")

load_dotenv()

# Initialize FastMCP Server with dependencies
mcp = FastMCP("Financial Knowledge Graph", dependencies=["uvicorn"])

# Shared Mistral Client
client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

# @mcp.tool()
# def query_graph_db(question: str) -> str:
#     """
#     SPECIALIZED TOOL: Query the Neo4j knowledge graph using natural language.
#     
#     USE THIS ONLY FOR:
#     - Complex graph algorithms (shortest path, centrality).
#     - Multi-hop relationship traversals (e.g. "Find shared investors").
#     - Highly specific graph-native queries.
#     
#     DO NOT USE THIS FOR:
#     - Simple listing/filtering (Use SQL).
#     - Standard reporting (Use SQL).
#     - Schema exploration (Use SQL).
#     """
#     logger.info(f"Tool Call: query_graph_db('{question}')")
#     try:
#         cypher = query_kg.generate_cypher(client, question)
#         logger.info(f"Generated Cypher: {cypher}")
#         
#         if not query_kg.is_safe_query(cypher):
#             return "Error: Query contained potentially unsafe write operations."
#             
#         driver = query_kg.GraphDatabase.driver(
#             query_kg.NEO4J_URI, auth=(query_kg.NEO4J_USER, query_kg.NEO4J_PASSWORD)
#         )
#         results = query_kg.run_cypher(driver, cypher)
#         driver.close()
#         
#         return f"Cypher:\n{cypher}\n\nResults:\n{query_kg.format_results(results)}"
#     except Exception as e:
#         logger.error(f"Error in query_graph_db: {e}", exc_info=True)
#         return f"Error: {str(e)}"

@mcp.tool()
def get_sql_schema(question: str, search_terms: list[str]) -> str:
    """
    STEP 1 OF 2 — MANDATORY INTERMEDIATE STEP. This tool returns table schemas only.
    You MUST always follow this with run_sql_query() to get actual data.
    NEVER present the schema output to the user as a final answer.

    Search for relevant SQL tables based on the user's question.
    Returns CREATE TABLE definitions for the identified tables.

    ARGUMENTS:
    - question: The original user question.
    - search_terms: Key business entities or table names from the question.
      Example: For "Who bought iPhones?", search_terms=["customers", "products", "iPhone"].

    WORKFLOW (you must complete ALL steps):
    1. Call get_sql_schema() ← you are here
    2. Read the returned schema carefully.
    3. Write an accurate SQL SELECT query using only the columns that exist in the schema.
    4. Call run_sql_query() with your SQL — this is the only way to get real data.
    5. Present run_sql_query() results to the user.
    """
    logger.info(f"Tool Call: get_sql_schema('{question}', {search_terms})")
    try:
        # Intelligent Graph Search (Shortest Path)
        tables = sql_agent.get_relevant_tables(search_terms)
        
        if not tables:
            return "No relevant tables found in the Schema Graph."
            
        logger.info(f"Identified Tables: {tables}")
        schemas = [sql_agent.get_table_schema(t) for t in tables]
        schema_text = "\n\n".join(schemas)
        footer = (
            "\n\n-- IMPORTANT: If your SQL query needs tables not shown above "
            "(e.g. 'customers', 'locations', 'stores'), call get_sql_schema() AGAIN "
            "with those specific table names as search_terms before writing any SQL. "
            "Never assume a table's columns — only use columns visible in a returned schema."
        )
        return schema_text + footer
    except Exception as e:
        logger.error(f"Error in get_sql_schema: {e}", exc_info=True)
        return f"Error: {str(e)}"

@mcp.tool()
def run_sql_query(query: str) -> str:
    """
    STEP 2 OF 2 — Execute a SQL query and return the actual data to the user.
    This is the FINAL step. Always call this after get_sql_schema().
    The results from this tool are what you present to the user as your answer.

    Executes a read-only SELECT query on the MySQL database.
    Returns results as a formatted table.

    RULES:
    - Only SELECT, SHOW, DESCRIBE, EXPLAIN are allowed.
    - Always use the exact column and table names from the schema returned by get_sql_schema().
    """
    logger.info(f"Tool Call: run_sql_query('{query}')")
    
    # Strict read-only check
    q_up = query.strip().upper()
    if not (q_up.startswith("SELECT") or q_up.startswith("SHOW") or q_up.startswith("DESCRIBE") or q_up.startswith("EXPLAIN")):
        return "Error: Only read-only queries (SELECT, SHOW, DESCRIBE, EXPLAIN) are allowed."
    if any(k in q_up for k in ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "GRANT ", "TRUNCATE ", "REPLACE ", "CREATE "]):
        return "Error: Query contains forbidden keywords. Only read-only queries are allowed."
        
    try:
        conn = sql_agent.mysql.connector.connect(
            host=sql_agent.MYSQL_HOST, port=sql_agent.MYSQL_PORT, 
            user=sql_agent.MYSQL_USER, password=sql_agent.MYSQL_PASSWORD, 
            database=sql_agent.MYSQL_DATABASE
        )
        cursor = conn.cursor()
        cursor.execute(query)
        
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        
        if not results:
            return (
                "Query executed successfully but returned 0 rows. "
                "DO NOT present this as a final answer. Instead:\n"
                "1. Check whether every table in your JOIN exists in the schema you retrieved.\n"
                "2. If a table is missing, call get_sql_schema() again with that table name as a search term.\n"
                "3. Verify the filter values (e.g. column names, city spellings) match the actual schema.\n"
                "4. Retry run_sql_query() with a corrected or simplified query."
            )
            
        header = " | ".join(columns) + "\n" + "-" * 40 + "\n"
        rows = "\n".join([" | ".join(str(x) for x in r) for r in results])
        return f"{header}{rows}"
        
    except Exception as e:
        logger.error(f"Error in run_sql_query: {e}", exc_info=True)
        return f"Error: {str(e)}"

import uvicorn
import anyio
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.middleware.cors import CORSMiddleware

port = int(os.getenv("PORT", 8000))

# Configure FastMCP settings
mcp.settings.host = "0.0.0.0"
mcp.settings.port = port

# Disable strict DNS-rebinding protection — Render proxies requests through its own
# infrastructure so the Host header won't be localhost, causing 421 errors otherwise.
mcp.settings.transport_security.enable_dns_rebinding_protection = False

# Add any extra allowed hosts from env (e.g. "kg-mcp-server.onrender.com")
extra_host = os.getenv("ALLOWED_HOST", "")
if extra_host:
    mcp.settings.transport_security.allowed_hosts.append(extra_host)
# Also allow all *.onrender.com hosts generically
mcp.settings.transport_security.allowed_hosts.extend(["*.onrender.com", "*.onrender.com:*"])

# Inject a custom health check route directly into FastMCP's underlying router
def health(request):
    return JSONResponse({"status": "ok"})

mcp._custom_starlette_routes.append(Route("/health", health))

# Build the ASGI app at module level so `uvicorn mcp_server:app` works on Render.
# CORSMiddleware is applied so browser clients can connect.
_starlette_app = mcp.streamable_http_app()
app = CORSMiddleware(
    _starlette_app,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    print(f"Starting Granular MCP Server on http://0.0.0.0:{port} (Streamable HTTP) ...", file=sys.stderr)

    async def run_server():
        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
        server = uvicorn.Server(config)
        await server.serve()

    anyio.run(run_server)

