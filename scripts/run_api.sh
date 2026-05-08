#!/bin/bash

# Script to run the FastAPI server
# Usage: ./scripts/run_api.sh

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting LSTM Forecasting API...${NC}"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Creating one...${NC}"
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Check if model exists
if [ ! -f "models/lstm_model.pt" ]; then
    echo -e "${RED}Model not found. Please train the model first:${NC}"
    echo "python scripts/train.py"
    exit 1
fi

# Set environment variables
export MODEL_PATH="models/lstm_model.pt"
export SCALER_PATH="models/scaler.pkl"
export LOG_LEVEL="INFO"

# Run the API
echo -e "${GREEN}API starting on http://localhost:8000${NC}"
echo -e "${GREEN}API documentation available at http://localhost:8000/docs${NC}"
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload