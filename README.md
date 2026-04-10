# Web Scraper & Content Extractor CLI

Production-grade web scraping and content extraction system with JavaScript rendering support.

## Features

### Scraper
- **JS Rendering**: Full browser-based rendering via Playwright
- **Multiple Modes**: Single URL, specific category, or batch processing
- **Concurrent Processing**: Async scraping with controlled concurrency
- **Reliability**: Retry logic, timeout handling, bot detection
- **Clean Output**: Parsed HTML with scripts/styles removed

### Extractor
- **Structured Extraction**: Extracts headings, paragraphs, lists, tables, code blocks
- **Multiple Output Formats**: JSON (structured) and TXT (plain text)
- **Preserves Hierarchy**: Maintains document structure and reading order
- **Metadata Extraction**: Captures titles, descriptions, URLs, and languages
- **Batch Processing**: Concurrent extraction with progress tracking

## Installation

```bash
# Run setup script (creates venv, installs dependencies)
bash setup.sh

# Or manually:
pip install -r requirements.txt
playwright install chromium
```

## Usage

### Scraper - Interactive Mode
```bash
python scraper/main.py
```

### Scraper - Command Line Options
```bash
# Single URL
python scraper/main.py -m 1 -u "https://example.com"

# Specific category from Excel
python scraper/main.py -m 2 -e data/urls.xlsx -c "sports"

# All categories
python scraper/main.py -m 3 -e data/urls.xlsx
```

### Extractor - Interactive Mode
```bash
python extractor/main.py
```

### Extractor - Command Line Options
```bash
# Extract all categories
python extractor/main.py --mode 1

# Extract specific category
python extractor/main.py --mode 2 --category Documentation_API

# Extract single file
python extractor/main.py --mode 3 --file output/Documentation_API/0a888172/parsed.html

# Configure directories
python extractor/main.py --mode 4

# With custom directories
python extractor/main.py --mode 1 --scraped-dir /path/to/output
```

## Project Structure

```
Classifier/
├── data/                                  # Input Excel files
├── output/ 
│   └── Category_Name/
│       ├── scraper.json                   # Scraper status for all URLs in category
│       ├── extractor.json                 # Extractor status for all URLs in category
│       └── abc123/                        # Unique ID for URL
│           ├── raw.html                   # Rendered HTML (scraper)
│           ├── parsed.html                # Cleaned HTML (scraper)
│           ├── data.json                  # Structured extraction (extractor)
│           └── data.txt                   # Plain text extraction (extractor)
├── scraper/                               # Scraping module
│   ├── main.py                            # Scraper entry point
│   └── src/
│       ├── cli/app.py                     # CLI interface
│       ├── core/
│       │   ├── excel_reader.py
│       │   ├── renderer.py                # Playwright browser
│       │   ├── parser.py                  # BeautifulSoup cleaner
│       │   ├── storage.py                 # File management
│       │   └── scraper.py                 # Main orchestrator
│       ├── utils/logger.py
│       └── config.py
├── extractor/                             # Extraction module
│   ├── main.py                            # Extractor entry point
│   └── src/
│       ├── cli/app.py                     # CLI interface
│       ├── core/
│       │   ├── document_extractor.py      # Main orchestrator
│       │   ├── html_cleaner.py            # HTML preprocessing
│       │   ├── content_parser.py          # Content parsing
│       │   ├── storage.py                 # Output management
│       │   └── extractor.py               # Batch processor
│       └── utils/logger.py
│       └── config.py
├── README.md
├── requirements.txt
└── setup.sh
```

## Configuration

### Scraper Config (`scraper/src/config.py`)
- `TIMEOUT`: Page load timeout (default: 30s)
- `MAX_CONCURRENT`: Concurrent scraping (default: 5)
- `MAX_RETRIES`: Retry attempts (default: 3)
- `ENABLE_SCROLL`: Lazy-load scrolling (default: True)

### Extractor Config (`extractor/src/config.py`)
- `MAX_CONCURRENT`: Concurrent file processing (default: 5)
- `MAX_CONCURRENT_CATEGORIES`: Concurrent categories (default: 3)
- `MIN_TEXT_LENGTH`: Minimum text length (default: 10)
- `OUTPUT_FORMATS`: Output formats (default: `["json", "txt"]`)

## Output

### Scraper Output

#### Category Mode
```
output/
  category_name/
    scraper.json
    abc123/
      raw.html           # Rendered HTML
      parsed.html        # Cleaned HTML (scripts/styles removed)
```

#### Single URL Mode
```
output/
  single_20240408_123456/
    scraper.json
    abc123/
      raw.html
      parsed.html
```

### Extractor Output

#### Category Mode
```
output/
  category_name/
    extractor.json
    abc123/
      data.json              # Structured content (JSON)
      data.txt               # Plain text content
```