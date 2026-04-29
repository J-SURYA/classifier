#!/bin/bash

# Web Scraper Setup Script

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "      Web Scraper, Extractor, Trainer & Predictor - Setup Script              "
echo "═══════════════════════════════════════════════════════════════════════════════"
echo

# Navigate to script directory
cd "$(dirname "$0")"

# Create virtual environment if not exists
if [ -d "venv" ]; then
    echo "[1/4] Virtual environment already exists, skipping..."
else
    echo "[1/4] Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install dependencies
echo "[2/4] Installing dependencies..."
source venv/bin/activate
pip install -r requirements.txt -q

# Install Playwright browser
echo "[3/4] Installing Playwright browser..."
playwright install chromium > /dev/null 2>&1

# Pre-download SBERT model
echo "[4/4] Pre-downloading SBERT model (all-MiniLM-L6-v2)..."
python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" 2>/dev/null
echo "      SBERT model ready."

echo
echo "✓ Setup complete!"
echo
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "                                  HOW TO RUN                                   "
echo "═══════════════════════════════════════════════════════════════════════════════"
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
echo "4. RUN TRAINER:"
echo "   python trainer/main.py -m 1"
echo
echo "   Options:"
echo "     -m 1                        Train on all categories"
echo "     -m 2 -c \"FAQs,Blog\"       Train on specific categories"
echo "     -m 3                        Show output directory info"
echo "     -m 4                        Configure directories"
echo "     -o PATH                     Set output directory"
echo "     -d PATH                     Set models directory"
echo
echo "5. RUN PREDICTOR:"
echo "   python predictor/main.py -m 1 -u https://example.com"
echo
echo "   Options:"
echo "     -m 1 -u URL                 Classify single URL"
echo "     -m 2 -f PATH -c COLUMN      Classify URLs from CSV"
echo "     -m 5 -l PATH -c COLUMN      Classify labelled workbook data"
echo "     -m 3                        Show prediction history"
echo "     -m 4                        Show predictor directories"
echo "     -r N                        Set top-N rank output"
echo "     -v VERSION                  Use specific model (or latest)"
echo "     -d PATH                     Set models directory"
echo "     -p PATH                     Set prediction output directory"
echo
echo "Or run interactively:"
echo "   python scraper/main.py        Interactive scraper"
echo "   python extractor/main.py      Interactive extractor"
echo "   python trainer/main.py        Interactive trainer"
echo "   python predictor/main.py      Interactive predictor"
echo