#!/usr/bin/env bash
# Build the macOS .app bundle. Run from anywhere; paths are resolved relative
# to this script. Must be run on macOS — PyInstaller doesn't cross-compile.
#
# Usage: packaging/build_mac.sh
# Output: dist/PlantColorAnalysis.app

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

if [ ! -d ".venv" ]; then
    echo "No .venv found in $PROJECT_ROOT — create one first:"
    echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

source .venv/bin/activate
pip install -q -r packaging/requirements-build.txt

echo "Regenerating app icon..."
python3 packaging/generate_icon.py

echo "Running PyInstaller..."
pyinstaller --noconfirm --clean packaging/plant_analysis.spec

echo ""
echo "Done. Built app: dist/PlantColorAnalysis.app"
echo "Launch it with: open dist/PlantColorAnalysis.app"
