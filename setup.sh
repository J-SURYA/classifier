#!/bin/bash

# Web Scraper Setup Script

echo "═══════════════════════════════════════════"
echo "       Web Scraper - Setup Script          "
echo "═══════════════════════════════════════════"
echo

# Navigate to script directory
cd "$(dirname "$0")"

# Create virtual environment if not exists
if [ -d "venv" ]; then
    echo "[1/3] Virtual environment already exists, skipping..."
else
    echo "[1/3] Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install dependencies
echo "[2/3] Installing dependencies..."
source venv/bin/activate
pip install -r requirements.txt -q

# Install Playwright browser
echo "[3/3] Installing Playwright browser..."
playwright install chromium > /dev/null 2>&1

echo
echo "✓ Setup complete!"
echo
echo "═══════════════════════════════════════════"
echo "              HOW TO RUN                   "
echo "═══════════════════════════════════════════"
echo
echo "1. ACTIVATE VIRTUAL ENVIRONMENT:"
echo "   source venv/bin/activate"
echo
echo "2. RUN SCRAPER:"
echo "   python scraper/main.py -m 3 -e data/Categories.xlsx"
echo
echo "   Options:"
echo "     -m 1 -u URL                 Scrape single URL"
echo "     -m 2 -e PATH -c NAME        Scrape specific category"
echo "     -m 3 -e PATH                Scrape all categories"
echo "     -m 4                        Configure directories"
echo "     -d PATH                     Set Excel data directory"
echo "     -o PATH                     Set output directory"
echo
echo "3. RUN EXTRACTOR:"
echo "   python extractor/main.py -m 1"
echo
echo "   Options:"
echo "     -m 1                        Extract all categories"
echo "     -m 2 -c NAME                Extract specific category"
echo "     -m 3 -u PATH                Extract single URL folder"
echo "     -m 3 -f PATH                Extract single parsed.html file"
echo "     -m 4                        Configure directories (scraped data only)"
echo "     -o PATH                     Set output directory"
echo
echo "Or run interactively:"
echo "   python scraper/main.py      # Interactive scraper"
echo "   python extractor/main.py    # Interactive extractor"
echo