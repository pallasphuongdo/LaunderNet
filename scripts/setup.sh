#!/usr/bin/env bash
# One-time setup on the Linux / RTX 4090 server.
set -euo pipefail
cd "$(dirname "$0")/.."

# Install the CUDA 12.4 build of PyTorch first (driver >= 550 required)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install the remaining dependencies and LaunderNet itself (editable)
pip install -r requirements.txt
pip install -e .

# Check Python, package versions, CUDA/GPU and the seven-case configuration
python -m laundernet.cli check-environment

# Download ETTracker reference material (SP-Dataset, TrackResult graphs; pinned commit)
python -m laundernet.cli fetch-references

# Build the SP label table with Formula 3, check seeds, build pseudo-ground truth
python -m laundernet.cli build-sp-dataset
python -m laundernet.cli derive-seeds --all-cases
python -m laundernet.cli build-ground-truth --all-cases

# Create .env for the Etherscan key if it does not exist yet
[ -f .env ] || cp .env.example .env
echo "Now put your free Etherscan API key into .env"
