"""Configuration for the predictor system."""

from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    MODELS_DIR = BASE_DIR / "models"
    PREDICTION_DIR = BASE_DIR / "prediction"
    LABELLED_DATA_DIR = BASE_DIR / "data/Predict.xlsx"

    # Model
    LATEST_FILE = "latest.json"
    DEFAULT_MODEL_VERSION = "latest"

    # Inference defaults
    DEFAULT_CLASSIFICATION_RANK = 1

    # Concurrency
    MAX_CONCURRENT = 5

    # Scraper settings
    TIMEOUT = 30000
    MAX_RETRIES = 3
    ENABLE_SCROLL = True
    DELAY_BETWEEN_REQUESTS = 0.5
    MIN_CONTENT_LENGTH = 100

    # Review thresholds
    LOW_CONFIDENCE_THRESHOLD = 0.20
    AMBIGUITY_MARGIN_THRESHOLD = 0.05
    MULTI_CATEGORY_RISK_THRESHOLD = 0.25
    HIGH_OUTLIER_THRESHOLD = 0.40
    MIN_CONTENT_WORDS = 200

    # Post-processing: level 1 calibration
    TEMPERATURE = 1.00

    # Post-processing: level 2 confidence zones
    PP_CONFIDENCE_HIGH_THRESHOLD = 0.75
    PP_CONFIDENCE_MEDIUM_THRESHOLD = 0.55

    # Post-processing: level 2 blend weights (ML, centroid)
    PP_CENTROID_WEIGHT_HIGH = (0.95, 0.05)
    PP_CENTROID_WEIGHT_MEDIUM = (0.90, 0.10)
    PP_CENTROID_WEIGHT_LOW = (0.85, 0.15)

    # Post-processing: level 3 outlier penalties by confidence zone
    PP_OUTLIER_PENALTY_HIGH = 0.97
    PP_OUTLIER_PENALTY_MEDIUM = 0.95
    PP_OUTLIER_PENALTY_LOW = 0.92
    PP_DIVERGENCE_MISMATCH_THRESHOLD = 0.15

    # Post-processing: level 4/5 confidence-aware boost scaling
    PP_BOOST_SCALE_HIGH = 0.40
    PP_BOOST_SCALE_MEDIUM = 0.80
    PP_BOOST_SCALE_LOW = 1.20
    PP_URL_BOOST_MULTIPLIER = 2.50
    HEURISTIC_BASE_BOOST = 0.06

    # Post-processing: Unknown gate (enabled)
    ENABLE_UNKNOWN_GATE = True
    UNKNOWN_LABEL = "Unknown"
    PP_UNKNOWN_CONFIDENCE_THRESHOLD = 0.15
    PP_UNKNOWN_MARGIN_THRESHOLD = 0.05
    PP_UNKNOWN_DIVERGENCE_THRESHOLD = 0.15

    # Post-processing: URL regex rules
    URL_PATTERN_RULES = [
        {
            "regex": r"/api(?:/|$)|/reference(?:/|$)|/docs?/api|/swagger|/redoc|/openapi",
            "category": "API_Documentation",
            "boost": 0.12,
        },
        {
            "regex": r"/faq(?:s)?(?:/|$)|/help(?:/|$)|/support(?:/|$)|/hc/|/knowledge-base|/kb/",
            "category": "FAQs",
            "boost": 0.12,
        },
        {
            "regex": r"/review(?:s)?(?:/|$)|/rating(?:s)?(?:/|$)|/testimonials|#reviews|/customer-reviews",
            "category": "Reviews",
            "boost": 0.12,
        },
        {
            "regex": r"/blog(?:/|$)|/article(?:/|$)|/news(?:/|$)|/post(?:/|$)|/story(?:/|$)|/category/",
            "category": "Articles_Blogs_Help_Docs",
            "boost": 0.18,
        },
        {
            "regex": r"blog\.google\.com|blog\.zoom\.us|blog\.dropbox\.com",
            "category": "Articles_Blogs_Help_Docs",
            "boost": 0.25,
        },
        {
            "regex": r"/about(?:/|$)|/company(?:/|$)|/our-story(?:/|$)|/who-we-are|/about-us",
            "category": "Company_Lead_Data",
            "boost": 0.15,
        },
        {
            "regex": r"/author(?:/|$)|/profile(?:/|$)|/people(?:/|$)|/team(?:/|$)|/member(?:/|$)|/user/",
            "category": "People_Lead_Data",
            "boost": 0.12,
        },
        {
            "regex": r"/career(?:/|$)|/job(?:/|$)|/employment|/recruitment|/vacancies",
            "category": "Jobs_Careers",
            "boost": 0.12,
        },
        {
            "regex": r"/property(?:/|$)|/real-estate(?:/|$)|/listing(?:/|$)|/for-sale|/for-rent",
            "category": "Real_Estate_Listings",
            "boost": 0.10,
        },
        {
            "regex": r"/hotel(?:/|$)|/booking(?:/|$)|/reservation|/flight|/trip|/travel",
            "category": "Ticket_Hotel_Reservations",
            "boost": 0.10,
        },
        {
            "regex": r"/shop(?:/|$)|/product(?:/|$)|/cart|/checkout|/buy|/pdp/",
            "category": "Ecommerce",
            "boost": 0.10,
        },
        {
            "regex": r"/course(?:/|$)|/learn/|/training|/tutorial|/lesson",
            "category": "Courses_Learning",
            "boost": 0.10,
        },
        {
            "regex": r"/restaurant(?:/|$)|/store-locator|/menu|/dining",
            "category": "Shops_Restaurants",
            "boost": 0.10,
        },
    ]

    PER_CATEGORY_UNKNOWN_CONFIG = {
        "Articles_Blogs_Help_Docs": {
            "unknown_confidence_threshold": 0.12,
            "unknown_margin_threshold": 0.05,
            "unknown_divergence_threshold": 0.15,
        },
        "Company_Lead_Data": {
            "unknown_confidence_threshold": 0.25,
            "unknown_margin_threshold": 0.10,
            "unknown_divergence_threshold": 0.12,
        },
        "People_Lead_Data": {
            "unknown_confidence_threshold": 0.30,
            "unknown_margin_threshold": 0.12,
            "unknown_divergence_threshold": 0.12,
        },
        "Reviews": {
            "unknown_confidence_threshold": 0.28,
            "unknown_margin_threshold": 0.10,
            "unknown_divergence_threshold": 0.12,
        },
        "Shops_Restaurants": {
            "unknown_confidence_threshold": 0.25,
            "unknown_margin_threshold": 0.08,
            "unknown_divergence_threshold": 0.12,
        },
    }

    # Extraction quality thresholds
    GOOD_MIN_BLOCKS = 10
    GOOD_MIN_WORDS = 200

    # Boilerplate detection
    BOILERPLATE_INLINE_RATIO = 0.40

    # Evidence settings
    TOP_EVIDENCE_CHUNKS = 5
    TOP_TOPIC_TERMS = 10

    # Expected primary language
    PRIMARY_LANGUAGE = "en"

    # Index file
    INDEX_FILE = "index.jsonl"

    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "predictor.log"
