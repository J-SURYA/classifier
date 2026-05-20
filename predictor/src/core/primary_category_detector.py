"""Primary Category Detector — Metadata-driven classification for ambiguous pages.

This module solves the "primary vs secondary" problem where a page contains
multiple category signals but only ONE is the primary purpose.

Example Problems Solved:
- Article with author bio → Article (not People_Lead_Data)
- Product page with reviews → Reviews IF reviews are primary content
- Help center with Q&A → Help Doc (not FAQs)
- Business directory with real estate → Directory (not Real_Estate_Listings)

Strategy:
1. Extract URL intent (path segments, domain patterns)
2. Analyze metadata (title, description, OpenGraph tags)
3. Detect structural dominance (which content type has most space)
4. Apply hierarchical rules: URL > Metadata > Structure > ML prediction
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from ..config import Config


@dataclass
class PrimaryCategorySignals:
    """Evidence for determining primary category intent."""
    
    # URL signals
    url_path_category: Optional[str] = None
    url_confidence: float = 0.0
    url_segments: List[str] = field(default_factory=list)
    
    # Metadata signals
    title_category: Optional[str] = None
    title_confidence: float = 0.0
    description_category: Optional[str] = None
    
    # Structural signals
    dominant_content_type: Optional[str] = None  # "review", "article", "faq", etc.
    content_type_ratio: float = 0.0  # percentage of page devoted to this type
    
    # Combined verdict
    primary_category: Optional[str] = None
    override_confidence: float = 0.0  # How confident we are to override ML
    evidence_chain: List[str] = field(default_factory=list)


class PrimaryCategoryDetector:
    """Detects primary category using metadata and structure, overriding ML when confident."""
    
    # URL path patterns that strongly indicate primary category
    URL_PRIMARY_PATTERNS = {
        "Articles_Blogs_Help_Docs": [
            r"^/blog(?:/|$)",
            r"^/article(?:s)?(?:/|$)",
            r"^/news(?:/|$)", 
            r"^/post(?:s)?(?:/|$)",
            r"^/story(?:/|$)",
            r"^/help(?:/|$)",
            r"^/docs?(?:/|$)",
            r"^/support/articles?(?:/|$)",
            r"^/knowledge-?base(?:/|$)",
            r"^/kb(?:/|$)",
            r"^/guide(?:s)?(?:/|$)",
            r"^/tutorial(?:s)?(?:/|$)",
            r"/hc/[^/]+/articles/",  # Help center article pattern
        ],
        "People_Lead_Data": [
            r"^/author(?:/|$)",
            r"^/profile(?:/|$)",
            r"^/team(?:/|$)",
            r"^/people(?:/|$)",
            r"^/user(?:/|$)",
            r"^/bio(?:/|$)",
        ],
        "Reviews": [
            r"^/review(?:s)?(?:/|$)",
            r"^/rating(?:s)?(?:/|$)",
            r"^/testimonial(?:s)?(?:/|$)",
            r"/reviews?(?:/|$)",  # Product/listing with /reviews path
            r"/product-reviews(?:/|$)",
            r"^/customer-reviews(?:/|$)",
            r"^/user-reviews(?:/|$)",
        ],
        "FAQs": [
            r"^/faq(?:s)?(?:/|$)",
            r"^/frequently-asked-questions(?:/|$)",
            r"^/questions(?:/|$)",
            r"^/help/faq(?:s)?(?:/|$)",
        ],
        "Shops_Restaurants": [
            r"^/directory(?:/|$)",
            r"^/listings?(?:/|$)",
            r"^/store-locator(?:/|$)",
            r"^/find-(?:a-)?(?:store|shop|restaurant)(?:/|$)",
            r"^/locations?(?:/|$)",
            r"^/businesses?(?:/|$)",
        ],
    }
    
    # Secondary URL patterns (weaker signals)
    URL_SECONDARY_PATTERNS = {
        "Articles_Blogs_Help_Docs": [
            r"/(?:about|company|team)/.*blog",  # Blog section on about page
            r"/category/",
            r"/tag/",
            r"/author/",  # Author archive, not individual article
            r"/profile/",
            r"/people/",
            r"/user/",
        ],
        "Reviews": [
            r"#reviews?$",  # Just an anchor to reviews section
            r"\?.*review",  # Query parameter, not main content
        ],
    }
    
    # Domain patterns that indicate site type
    DOMAIN_PRIMARY_PATTERNS = {
        "Reviews": [
            r"^(?:www\.)?(?:trustpilot|yelp|tripadvisor|mouthshut|consumeraffairs|sitejabber)",
            r"reviews?\.",  # reviews.example.com
            r"ratings?\.",
        ],
        "Articles_Blogs_Help_Docs": [
            r"^(?:www\.)?(?:medium|substack|dev\.to|hashnode|blogger)",
            r"^blog\.",
            r"^help\.",
            r"^support\.",
            r"^docs?\.",
            r"^kb\.",
        ],
        "FAQs": [
            r"^faq\.",
            r"^questions?\.",
        ],
    }
    
    # Title patterns indicating primary category
    TITLE_PRIMARY_PATTERNS = {
        "Articles_Blogs_Help_Docs": [
            r"^(?:How to|Guide to|Tutorial:|Learn)",
            r"\|\s*Blog$",
            r"\|\s*Articles?$",
            r"\|\s*Help Center$",
            r"\|\s*Support$",
            r"- (?:Blog|Article|News|Story)",
        ],
        "Reviews": [
            r"(?:Reviews?|Ratings?|Testimonials?)\s*[-:|]",
            r"[-:|]\s*(?:Reviews?|Ratings?|Testimonials?)$",
            r"^\d+(?:\.\d+)?\s*(?:Stars?|★)",  # "4.5 Stars - Product Name"
            r"Customer (?:Reviews?|Ratings?|Feedback)",
        ],
        "FAQs": [
            r"^FAQ(?:s)?(?:\s*[-:|])?",
            r"Frequently Asked Questions",
            r"Questions (?:and|&) Answers",
            r"^Q&A(?:\s*[-:|])?",
        ],
    }
    
    # Content structure patterns in structured_content blocks
    STRUCTURE_INDICATORS = {
        "Articles_Blogs_Help_Docs": {
            "heading_keywords": ["introduction", "conclusion", "overview", "background", "summary"],
            "block_types": ["paragraph", "heading", "list"],
            "min_paragraph_ratio": 0.40,  # At least 40% paragraphs
        },
        "Reviews": {
            "heading_keywords": ["review", "rating", "customer", "testimonial", "feedback"],
            "block_types": ["quote", "list_item"],  # Reviews often formatted as quotes/lists
            "min_quote_ratio": 0.15,  # Reviews have many quotes
        },
        "FAQs": {
            "heading_keywords": ["question", "answer", "faq", "q&a"],
            "block_types": ["list", "heading"],
            "min_heading_ratio": 0.20,  # FAQs have many H3/H4 headings
        },
    }
    
    def __init__(self):
        pass
    
    def detect(
        self,
        url: str,
        data_json: dict,
        ml_prediction: str,
        ml_confidence: float,
        ml_all_scores: Dict[str, float],
    ) -> PrimaryCategorySignals:
        """
        Determine if metadata/structure indicate a different primary category.
        
        Returns:
            PrimaryCategorySignals with override recommendation
        """
        signals = PrimaryCategorySignals()
        
        # Extract metadata
        metadata = data_json.get("metadata", {})
        title = metadata.get("title", "")
        description = metadata.get("description", "")
        structured_content = data_json.get("structured_content", [])
        
        # 1. URL Analysis (highest confidence)
        url_cat, url_conf, url_segs = self._analyze_url(url)
        signals.url_path_category = url_cat
        signals.url_confidence = url_conf
        signals.url_segments = url_segs
        if url_cat:
            signals.evidence_chain.append(f"url_path:{url_cat}@{url_conf:.2f}")
        
        # 2. Metadata Analysis
        title_cat, title_conf = self._analyze_title(title)
        signals.title_category = title_cat
        signals.title_confidence = title_conf
        if title_cat:
            signals.evidence_chain.append(f"title:{title_cat}@{title_conf:.2f}")
        
        desc_cat = self._analyze_description(description)
        signals.description_category = desc_cat
        if desc_cat:
            signals.evidence_chain.append(f"description:{desc_cat}")
        
        # 3. Structure Analysis
        dom_type, type_ratio = self._analyze_structure(structured_content)
        signals.dominant_content_type = dom_type
        signals.content_type_ratio = type_ratio
        if dom_type:
            signals.evidence_chain.append(f"structure:{dom_type}@{type_ratio:.2f}")
        
        # 4. Decision Logic: When to override ML prediction
        signals.primary_category, signals.override_confidence = self._decide_override(
            signals,
            ml_prediction,
            ml_confidence,
            ml_all_scores,
        )
        
        return signals
    
    def _analyze_url(self, url: str) -> Tuple[Optional[str], float, List[str]]:
        """
        Analyze URL structure to determine primary category.
        
        Returns:
            (category, confidence, path_segments)
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            path = parsed.path.lower()
        except Exception:
            return None, 0.0, []
        
        # Extract meaningful path segments
        segments = [
            s for s in path.split("/")
            if s and s not in {"www", "en", "us", "uk", "index", "home", "page"}
            and not s.isdigit()
        ]
        
        # Help center node pages should remain FAQs, not Articles.
        if re.match(r"^(?:help|support)\.", domain) and "/node/" in path:
            return "FAQs", 0.85, segments

        # Profile paths on blogging platforms should map to People_Lead_Data.
        if self._is_profile_on_blog_domain(domain, path):
            return "People_Lead_Data", 0.75, segments

        # Help center article URLs should remain FAQs, not Articles.
        if "/hc/" in path and "/articles/" in path:
            return "FAQs", 0.90, segments

        # Domain-level patterns (medium-high confidence)
        for category, patterns in self.DOMAIN_PRIMARY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, domain):
                    return category, 0.75, segments
        
        # Path-level primary patterns (high confidence)
        for category, patterns in self.URL_PRIMARY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, path):
                    # Check if it's NOT a secondary pattern
                    is_secondary = any(
                        re.search(sec_pattern, path)
                        for sec_pattern in self.URL_SECONDARY_PATTERNS.get(category, [])
                    )
                    if not is_secondary:
                        return category, 0.85, segments
        
        return None, 0.0, segments

    @staticmethod
    def _is_profile_on_blog_domain(domain: str, path: str) -> bool:
        """Detect author/profile paths on blog platforms (e.g., /@user, /user)."""
        if not domain or not path:
            return False

        blog_domains = (
            "medium.com",
            "dev.to",
            "substack.com",
            "hashnode.com",
        )
        if not any(domain.endswith(d) for d in blog_domains):
            return False

        if path.startswith("/@"):
            return True

        segments = [s for s in path.split("/") if s]
        if len(segments) == 1:
            single = segments[0]
            if single not in {"blog", "articles", "stories", "tags", "tag", "category"}:
                return True

        return False
    
    def _analyze_title(self, title: str) -> Tuple[Optional[str], float]:
        """
        Analyze page title for category indicators.
        
        Returns:
            (category, confidence)
        """
        if not title or len(title) < 10:
            return None, 0.0
        
        for category, patterns in self.TITLE_PRIMARY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, title, re.IGNORECASE):
                    return category, 0.70
        
        return None, 0.0
    
    def _analyze_description(self, description: str) -> Optional[str]:
        """Analyze meta description for weak category hints."""
        if not description or len(description) < 20:
            return None
        
        desc_lower = description.lower()
        
        # Weak signals only
        if "review" in desc_lower or "rating" in desc_lower:
            return "Reviews"
        if "faq" in desc_lower or "frequently asked" in desc_lower:
            return "FAQs"
        if any(word in desc_lower for word in ["blog", "article", "guide", "tutorial"]):
            return "Articles_Blogs_Help_Docs"
        
        return None
    
    def _analyze_structure(self, structured_content: List[dict]) -> Tuple[Optional[str], float]:
        """
        Analyze content block distribution to detect dominant content type.
        
        Returns:
            (content_type, ratio) where ratio is percentage of page devoted to that type
        """
        if not structured_content:
            return None, 0.0
        
        total_blocks = len(structured_content)
        block_types = {}
        heading_keywords = {}
        
        # Count block types
        for block in structured_content:
            block_type = block.get("type", "")
            block_types[block_type] = block_types.get(block_type, 0) + 1
            
            # Extract heading keywords
            if block_type == "heading" and block.get("content"):
                content_lower = block["content"].lower()
                for word in ["review", "rating", "faq", "question", "answer", "testimonial"]:
                    if word in content_lower:
                        heading_keywords[word] = heading_keywords.get(word, 0) + 1
        
        # Calculate ratios
        paragraph_ratio = block_types.get("paragraph", 0) / total_blocks
        quote_ratio = block_types.get("quote", 0) / total_blocks
        heading_ratio = block_types.get("heading", 0) / total_blocks
        list_ratio = block_types.get("list", 0) / total_blocks
        
        # Detect Reviews structure
        review_score = (
            (quote_ratio * 2.0) +  # Quotes are strong review indicator
            (heading_keywords.get("review", 0) / max(total_blocks, 1)) +
            (heading_keywords.get("rating", 0) / max(total_blocks, 1))
        )
        
        # Detect Article structure
        article_score = paragraph_ratio * 1.5 if paragraph_ratio >= 0.40 else 0.0
        
        # Detect FAQ structure
        faq_score = (
            (heading_ratio * 1.5) if heading_ratio >= 0.20 else 0.0 +
            (heading_keywords.get("question", 0) / max(total_blocks, 1)) * 2.0 +
            (heading_keywords.get("faq", 0) / max(total_blocks, 1)) * 2.0
        )
        
        # Choose dominant type
        scores = {
            "Reviews": review_score,
            "Articles_Blogs_Help_Docs": article_score,
            "FAQs": faq_score,
        }
        
        if max(scores.values()) > 0.30:
            dominant = max(scores, key=scores.get)
            return dominant, round(scores[dominant], 4)
        
        return None, 0.0
    
    def _decide_override(
        self,
        signals: PrimaryCategorySignals,
        ml_prediction: str,
        ml_confidence: float,
        ml_all_scores: Dict[str, float],
    ) -> Tuple[Optional[str], float]:
        """
        Decide whether to override ML prediction based on accumulated signals.
        
        Strategy:
        - High-confidence URL/title match → override if ML is uncertain
        - Multiple weak signals agree → override if ML is ambiguous
        - ML is already correct → don't override
        
        Returns:
            (category_to_use, override_confidence)
        """
        # Collect all category suggestions with their confidence
        suggestions: Dict[str, List[float]] = {}
        
        if signals.url_path_category:
            suggestions.setdefault(signals.url_path_category, []).append(signals.url_confidence)
        
        if signals.title_category:
            suggestions.setdefault(signals.title_category, []).append(signals.title_confidence)
        
        if signals.description_category:
            suggestions.setdefault(signals.description_category, []).append(0.30)  # Weak signal
        
        if signals.dominant_content_type and signals.content_type_ratio > 0.30:
            suggestions.setdefault(signals.dominant_content_type, []).append(
                signals.content_type_ratio * 0.80  # Scale structure signal
            )
        
        # No override signals
        if not suggestions:
            return None, 0.0
        
        # Calculate aggregated confidence per category
        aggregated = {
            cat: max(confidences)  # Use highest confidence signal
            for cat, confidences in suggestions.items()
        }
        
        # Find strongest signal
        best_signal_cat = max(aggregated, key=aggregated.get)
        best_signal_conf = aggregated[best_signal_cat]
        
        # Decision rules
        
        # Rule 1: ML already predicted the signal category → no override needed
        if best_signal_cat == ml_prediction:
            return None, 0.0
        
        # Rule 2: Very high confidence signal (URL/title match) + ML is uncertain
        if best_signal_conf >= 0.75 and ml_confidence < 0.50:
            return best_signal_cat, best_signal_conf
        
        # Rule 3: High confidence signal + ML top category is close to signal category
        ml_signal_score = ml_all_scores.get(best_signal_cat, 0.0)
        ml_top_score = ml_all_scores.get(ml_prediction, 0.0)
        score_gap = ml_top_score - ml_signal_score
        
        if best_signal_conf >= 0.70 and score_gap < 0.15:
            # Signal category is close in ML scores, boost it
            return best_signal_cat, best_signal_conf * 0.85
        
        # Rule 4: Multiple signals agree on same category (consensus)
        if len(suggestions.get(best_signal_cat, [])) >= 2 and best_signal_conf >= 0.65:
            if ml_confidence < 0.60:
                return best_signal_cat, best_signal_conf * 0.75
        
        # Rule 5: Structural signal strongly disagrees with ML
        if (
            signals.dominant_content_type
            and signals.dominant_content_type != ml_prediction
            and signals.content_type_ratio >= 0.50
            and ml_confidence < 0.45
        ):
            return signals.dominant_content_type, signals.content_type_ratio * 0.70
        
        # No override
        return None, 0.0
    
    def should_boost_category(
        self,
        signals: PrimaryCategorySignals,
        target_category: str,
        ml_confidence: float,
    ) -> float:
        """
        Determine boost amount for a specific category based on signals.
        Used for softer adjustments when full override isn't justified.
        
        Returns:
            Boost amount (0.0 to 0.30)
        """
        if not signals.evidence_chain:
            return 0.0
        
        boost = 0.0
        
        # URL path matches target
        if signals.url_path_category == target_category:
            boost += signals.url_confidence * 0.35
        
        # Title matches target  
        if signals.title_category == target_category:
            boost += signals.title_confidence * 0.25
        
        # Structure matches target
        if signals.dominant_content_type == target_category:
            boost += signals.content_type_ratio * 0.20
        
        # Description matches target (weak)
        if signals.description_category == target_category:
            boost += 0.10
        
        # Cap boost and reduce if ML is already confident
        max_boost = 0.30 if ml_confidence < 0.50 else 0.15
        return min(boost, max_boost)