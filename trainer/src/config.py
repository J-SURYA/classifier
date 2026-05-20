"""Configuration for the trainer system."""
from pathlib import Path


class Config:
    # Paths
    BASE_DIR = Path(__file__).parent.parent.parent
    OUTPUT_DIR = BASE_DIR / "output/result"
    MODELS_DIR = BASE_DIR / "models"
    
    # Source files
    EXTRACTOR_REPORT = "extractor.json"
    EXTRACTED_TEXT = "data.txt"
    EXTRACTED_JSON = "data.json"
    
    # Train/test split
    TRAIN_RATIO = 0.80
    MIN_CONTENT_WORDS = 200
    MIN_USABLE_PAGES_PER_CATEGORY = 40
    
    # Model settings
    SBERT_MODEL = "all-MiniLM-L6-v2"
    RANDOM_SEED = 42
    MAX_CONCURRENT = 4
    DEFAULT_TEMPERATURE = 1.0
    TEMP_GRID_MIN = 0.6
    TEMP_GRID_MAX = 2.0
    TEMP_GRID_STEPS = 15

    # Trainer post-processing (evaluation-only)
    ENABLE_POSTPROCESS_EVAL = True
    PP_CONFIDENCE_HIGH_THRESHOLD = 0.75
    PP_CONFIDENCE_MEDIUM_THRESHOLD = 0.55
    PP_BOOST_SCALE_HIGH = 0.40
    PP_BOOST_SCALE_MEDIUM = 0.80
    PP_BOOST_SCALE_LOW = 1.20
    PP_URL_BOOST_MULTIPLIER = 2.50

    PP_CENTROID_WEIGHT_HIGH = (0.95, 0.05)
    PP_CENTROID_WEIGHT_MEDIUM = (0.90, 0.10)
    PP_CENTROID_WEIGHT_LOW = (0.85, 0.15)

    PP_OUTLIER_PENALTY_HIGH = 0.97
    PP_OUTLIER_PENALTY_MEDIUM = 0.95
    PP_OUTLIER_PENALTY_LOW = 0.92
    PP_DIVERGENCE_MISMATCH_THRESHOLD = 0.15
    UNKNOWN_LABEL = "Unknown"

    # Trainer unknown gate (post-processing, evaluation-only)
    ENABLE_UNKNOWN_GATE = True
    PP_UNKNOWN_CONFIDENCE_THRESHOLD = 0.15
    PP_UNKNOWN_MARGIN_THRESHOLD = 0.05
    PP_UNKNOWN_DIVERGENCE_THRESHOLD = 0.15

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
            "regex": r"(?:^https?://blog\.|/blog(?:/|$))|/article(?:/|$)|/news(?:/|$)|/post(?:/|$)|/story(?:/|$)|/category/",
            "category": "Articles_Blogs_Help_Docs",
            "boost": 0.18,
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
    
    # Chunking settings
    ENABLE_CHUNKING = True
    CHUNK_SIZE = 200
    CHUNK_OVERLAP = 50
    MAX_CHUNKS_PER_PAGE = 50
    
    # Versioned output
    MODEL_FILE_TEMPLATE = "classifier_{version}.pkl"
    REPORT_FILE_TEMPLATE = "trainer_{version}.json"
    LATEST_FILE = "latest.json"
    MAX_MODEL_VERSIONS = 10
    
    # Logging
    LOG_LEVEL = "INFO"
    LOG_FILE = BASE_DIR / "training.log"