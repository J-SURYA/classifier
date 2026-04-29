# Web Scraper, Extractor, Trainer & Predictor CLI

Production-grade web scraping, content extraction, and webpage classification system.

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

### Trainer
- **Model**: Sentence-BERT (`all-MiniLM-L6-v2`) + Logistic Regression
- **Split**: 80% train / 20% test per category, drawn from `extractor.json`
- **Outputs**: Versioned model artefact + versioned `trainer_*.json` report
  with accuracy, classification report, confusion matrix, and per-category lists
- **Centroids**: Per-category embedding centroids stored alongside the model
  for downstream outlier scoring during prediction

### Predictor
- **Input Modes**: Single URL, CSV batch classification, or labelled workbook evaluation
- **Runtime Pipeline**: Scrape + extract + classify in one flow per URL
- **Model Selection**: Uses `latest` or an explicit model version
- **Review Signals**: Confidence, ambiguity, outlier, and extraction quality checks
- **Outputs**: Per-URL `prediction.json` (success only), batch `results.json`, and labelled evaluation `results.json` with accuracy stats

## Installation

```bash
# Run setup script (creates venv, installs dependencies, downloads SBERT model)
bash setup.sh

# Or manually:
pip install -r requirements.txt
playwright install chromium
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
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

# Configure directories
python scraper/main.py -m 4

# With custom directories
python scraper/main.py -m 3 -e data/urls.xlsx -d /path/to/data -o /path/to/output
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
python extractor/main.py --mode 3 --file output/result/Documentation_API/0a888172/parsed.html

# Configure directories
python extractor/main.py --mode 4

# With custom directories
python extractor/main.py --mode 1 --scraped-dir /path/to/output
```

### Trainer - Interactive Mode
```bash
python trainer/main.py
```

### Trainer - Command Line Options
```bash
# Train on all categories
python trainer/main.py --mode 1

# Train on specific categories
python trainer/main.py --mode 2 --categories "FAQs,Blog,Documentation"

# Show output directory info
python trainer/main.py --mode 3

# Configure directories
python trainer/main.py --mode 4

# Custom directories
python trainer/main.py --mode 1 --output-dir /path/to/output --models-dir /path/to/models
```

### Predictor - Interactive Mode
```bash
python predictor/main.py
```

### Predictor - Command Line Options
```bash
# Classify single URL
python predictor/main.py --mode 1 --url "https://example.com"

# Classify URLs from CSV
python predictor/main.py --mode 2 -f data/Test.csv -c URL

# Classify labelled workbook data
python predictor/main.py --mode 5 -l data/Predict.xlsx -c URL

# Show prediction history
python predictor/main.py --mode 3

# Show configured directories
python predictor/main.py --mode 4

# Use custom model and rank
python predictor/main.py --mode 1 -u "https://example.com" -v latest -r 5

# With custom directories
python predictor/main.py --mode 2 -f data/Test.csv -c URL -d /path/to/models -p /path/to/prediction

# Labelled workbook with custom directories
python predictor/main.py --mode 5 -l data/Predict.xlsx -c URL -d /path/to/models -p /path/to/prediction
```

## Project Structure

```
Classifier/
├── data/                                  # Input Excel files
├── output/ 
│   └── result/
│       └── Category_Name/
│           ├── scraper.json               # Scraper status for all URLs in category
│           ├── extractor.json             # Extractor status for all URLs in category  ← trainer reads this
│           └── abc123/                    # Unique ID for URL
│               ├── raw.html               # Rendered HTML (scraper)
│               ├── parsed.html            # Cleaned HTML (scraper)
│               ├── data.json              # Structured extraction (extractor)
│               └── data.txt               # Plain text extraction (extractor)  ← trainer reads this
├── models/                                # Saved model artefacts
│   ├── classifier_v*.pkl                  # SBERT + LR + centroids
│   ├── trainer_v*.json                    # Training run report
│   └── latest.json                        # Pointer to latest model/report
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
│       ├── utils/logger.py
│       └── config.py
├── trainer/                               # Training module
│   ├── main.py                            # Trainer entry point
│   └── src/
│       ├── cli/app.py                     # CLI interface
│       ├── core/
│       │   ├── data_loader.py             # Reads extractor.json, splits 80/20
│       │   ├── model_trainer.py           # SBERT encode + LR fit + centroids
│       │   ├── storage.py                 # Saves trainer.json report
│       │   └── trainer.py                 # Orchestrator
│       ├── utils/logger.py
│       └── config.py
├── predictor/                             # Prediction module
│   ├── main.py                            # Predictor entry point
│   └── src/
│       ├── cli/app.py                     # CLI interface
│       ├── core/
│       │   ├── predictor.py               # Orchestrator
│       │   ├── page_loader.py             # Runtime scrape + extract loader
│       │   ├── model_loader.py            # Loads trained model artefacts
│       │   ├── classifier.py              # LR inference + rank output
│       │   ├── review_evaluator.py        # Review + Unknown rejection logic
│       │   └── storage.py                 # prediction.json, results.json, index.jsonl
│       ├── utils/logger.py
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

### Trainer Config (`trainer/src/config.py`)
- `TRAIN_RATIO`: Fraction of pages used for training (default: 0.80)
- `MIN_CONTENT_WORDS`: Minimum words for a page to be included (default: 200)
- `MIN_USABLE_PAGES_PER_CATEGORY`: Minimum pages needed per category (default: 40)
- `SBERT_MODEL`: Sentence-BERT model name (default: `all-MiniLM-L6-v2`)
- `RANDOM_SEED`: Shuffle seed for reproducible splits (default: 42)
- `ENABLE_CHUNKING`: Enable chunking for long documents (default: True)
- `CHUNK_SIZE`: Words per chunk (default: 200, approx 256 tokens)
- `CHUNK_OVERLAP`: Words overlap between chunks (default: 50)
- `MAX_CHUNKS_PER_PAGE`: Maximum chunks per page (default: 50)

### Predictor Config (`predictor/src/config.py`)
- `DEFAULT_MODEL_VERSION`: Model version to load (default: `latest`)
- `DEFAULT_CLASSIFICATION_RANK`: Top-N predictions returned (default: 1)
- `MAX_CONCURRENT`: Concurrent URL processing for CSV mode (default: 5)
- `LOW_CONFIDENCE_THRESHOLD`: Review flag threshold for low-confidence predictions
- `AMBIGUITY_MARGIN_THRESHOLD`: Review flag threshold for top-1 vs top-2 ambiguity
- `UNKNOWN_CONFIDENCE_THRESHOLD`: Confidence threshold for assigning `Unknown`
- `UNKNOWN_AMBIGUITY_MARGIN_THRESHOLD`: Margin threshold for assigning `Unknown`
- `PREDICTION_DIR`: Root directory for predictor outputs

## Output

### Scraper Output

#### Category Mode
```
output/
  result/
    category_name/
      scraper.json
      abc123/
        raw.html           # Rendered HTML
        parsed.html        # Cleaned HTML (scripts/styles removed)
```

#### Single URL Mode
```
output/
  result/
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
  result/
    category_name/
      extractor.json
      abc123/
        data.json              # Structured content (JSON)
        data.txt               # Plain text content
```

### Trainer Output
```
models/
  classifier_v*.pkl          # Pickled model (SBERT + LR + centroids)
  trainer_v*.json            # Training report with metrics
  latest.json                # Pointer to latest model/report
```

### Predictor Output

#### Single URL Mode
```
prediction/
  <url_id>/
    raw.html                 # Runtime scraped HTML
    parsed.html              # Cleaned HTML
    data.json                # Runtime extraction output
    data.txt                 # Runtime extraction text
    prediction.json          # Detailed prediction output (success only)
    results.json             # Single-run summary
```

#### CSV Mode
```
prediction/
  csv_<timestamp>/
    <url_id>/                # Present for successful URLs
      raw.html
      parsed.html
      data.json
      data.txt
      prediction.json
    results.json             # Batch summary (includes failed URLs)
  index.jsonl                # Success history index
```

#### Labelled Mode
```
prediction/
  labelled_<timestamp>/
    <url_id>/                # Present for successful URLs
      raw.html
      parsed.html
      data.json
      data.txt
      prediction.json
    results.json             # Labelled test summary with accuracy stats
```

## Pipeline Order

```
scraper  →  extractor  →  trainer  →  predictor
```

## trainer.json — Output Report Structure

```json
{
  "timestamp": "2026-04-13T10:22:00",
  "model_file": "models/classifier.pkl",
  "sbert_model": "all-MiniLM-L6-v2",
  "split_ratio": { "train": 0.75, "test": 0.25 },
  "stats": {
    "categories": 5,
    "total_train": 312,
    "total_test": 104,
    "accuracy": 0.9231
  },
  "classification_report": "...",
  "confusion_matrix": [[...]],
  "categories": ["Blog", "FAQs", "Docs", "Tutorial", "Reference"],
  "per_category": [
    {
      "category": "FAQs",
      "total_in_extractor": 93,
      "skipped": 8,
      "usable": 85,
      "train": 64,
      "test": 21,
      "train_pages": [{ "file_id": "...", "url": "...", "word_count": 1240 }],
      "test_pages":  [{ "file_id": "...", "url": "...", "word_count": 860  }]
    }
  ]
}
```