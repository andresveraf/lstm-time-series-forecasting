#!/bin/bash

# Script to run the Streamlit dashboard
# Usage: ./scripts/run_dashboard.sh

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting LSTM Forecasting Dashboard...${NC}"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Creating one...${NC}"
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Check if API is running
if ! curl -s http://localhost:8000/health > /dev/null; then
    echo -e "${YELLOW}API is not running. Start it with: ./scripts/run_api.sh${NC}"
    echo -e "${YELLOW}Dashboard will attempt to connect anyway...${NC}"
fi

# Set environment variables
export API_URL="http://localhost:8000"

# Run the dashboard
echo -e "${GREEN}Dashboard starting on http://localhost:8501${NC}"
streamlit run src/dashboard/app.py --server.port 8501 --server.address 0.0.0.0