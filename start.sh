#!/bin/sh
# Start ingestion API on port 9094 in the background
uvicorn ingestion_api:app --host 0.0.0.0 --port 9094 &

# Start A2A agent server on port 10001 in the foreground
python __main__.py --host 0.0.0.0 --port 10001

# Made with Bob
