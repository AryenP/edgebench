#!/usr/bin/env bash
# Prompts for the Qualcomm AI Hub API token (hidden input) and stores it in ~/.qai_hub/.
cd "$(dirname "$0")/.."
read -r -s -p "Paste your AI Hub API token and press Enter (it will not be shown): " TOK
echo
.venv-tools/bin/qai-hub configure --api_token "$TOK" && echo "Saved. You can close this window."
