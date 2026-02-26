# Use a lightweight Python base image
FROM python:3.11-slim

# Set environment variables to optimize Python execution
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# Set the working directory
WORKDIR /app

# Install dependencies before copying the code to leverage Docker layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy the necessary application code
COPY mcp_server.py sql_agent.py query_kg.py ./

# Expose the port (Render will dynamically inject $PORT but defaults to 8000 here)
EXPOSE 8000

# Run the MCP server
CMD ["python", "mcp_server.py"]
