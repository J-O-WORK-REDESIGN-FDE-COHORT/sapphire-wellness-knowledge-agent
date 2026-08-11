# Use Python 3.11 slim image as base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY __main__.py .
COPY agent.py .
COPY agent_executor.py .
COPY ingestion_api.py .
COPY ingestion_service.py .
COPY observability.py .
COPY prompts.py .
COPY start.sh .

# Make startup script executable
RUN chmod +x start.sh

# Expose A2A agent port and ingestion API port
EXPOSE 10001
EXPOSE 9094

# Health check (A2A server)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:10001/')" || exit 1

# Run both services via startup script
CMD ["sh", "start.sh"]
