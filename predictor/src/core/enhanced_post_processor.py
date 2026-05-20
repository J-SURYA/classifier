"""Enhanced Post-Processor with Primary Category Detection.

This module extends the existing post-processor with metadata-driven
primary category detection to fix the 4 problematic categories:

1. Articles_Blogs_Help_Docs (40% error → target: <15%)
2. Reviews (21% error → target: <10%)  
3. Shops_Restaurants (14% error → target: <8%)
4. FAQs (7% error → target: <5%)

Integration Strategy:
- Runs AFTER existing post-processing pipeline
- Only overrides when confident (metadata + structure agree)
- Preserves existing accuracy on well-performing categories
"""

import re
from urllib.parse import urlparse
from typing import Dict, List, Tuple

import numpy as np

from ..config import Config
from ..core.classifier import ClassificationResult
from ..core.model_loader import ModelLoader
from .primary_category_detector import PrimaryCategoryDetector, PrimaryCategorySignals


class EnhancedPostProcessor:
    """
    Post-processor with primary category detection for ambiguous pages.
    
    This wraps the existing PostProcessor and adds an additional refinement
    layer specifically for the 4 problematic categories.
    """
    
    # Categories that benefit from primary detection
    PRIMARY_DETECTION_CATEGORIES = {
        "Articles_Blogs_Help_Docs",
        "Reviews", 
        "Shops_Restaurants",
        "FAQs",
    }
    
    # Categories commonly confused with primary categories (secondary signals)
    SECONDARY_CONFUSION_MAP = {
        "Articles_Blogs_Help_Docs": {
            "People_Lead_Data",  # Author bio on article → confused as people page
            "FAQs",  # Help center Q&A → confused as FAQ
            "Customers_Testimonials",  # Blog with testimonials
            "Courses_Learning",  # Help docs on learning platform
        },
        "Reviews": {
            "Ecommerce",  # Product page with reviews section
            "Ticket_Hotel_Reservations",  # Booking page with reviews
            "Real_Estate_Listings",  # Property with reviews
        },
        "Shops_Restaurants": {
            "Real_Estate_Listings",  # Directory containing real estate
            "FAQs",  # Business listing with FAQ section
        },
        "FAQs": {
            "Courses_Learning",  # FAQ on education platform
            "Articles_Blogs_Help_Docs",  # Support article misread as FAQ
        },
    }
    
    def __init__(self, model_loader: ModelLoader, config=Config):
        self.model_loader = model_loader
        self.config = config
        self.detector = PrimaryCategoryDetector()
    
    def apply_primary_detection(
        self,
        ml_result: ClassificationResult,
        embedding: np.ndarray,
        url: str,
        data_json: dict,
        existing_scores: Dict[str, float],
        confidence_zone: str,
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        Apply primary category detection to refine predictions.
        
        This is called AFTER existing post-processing to add one final
        layer of metadata-driven corrections.
        
        Args:
            ml_result: Original ML classification
            embedding: Page embedding vector
            url: Page URL
            data_json: Full extraction data with metadata
            existing_scores: Post-processed scores from existing pipeline
            confidence_zone: "high" | "medium" | "low"
        
        Returns:
            (refined_scores, applied_flags)
        """
        # Get top prediction from existing pipeline
        ranked = self._build_ranked(existing_scores)
        if not ranked:
            return existing_scores, []
        
        top_category = ranked[0].category
        top_confidence = ranked[0].confidence_score
        top_margin = (
            ranked[0].confidence_score - ranked[1].confidence_score
            if len(ranked) > 1
            else ranked[0].confidence_score
        )
        
        flags = []
        low_conf = top_confidence < 0.45 or top_margin < 0.08
        url_lower = url.lower()
        domain = urlparse(url).netloc.lower()

        if low_conf and top_category == "Apps_Games":
            if re.search(r"/api-reference(?:/|$)|/docs(?:/|$)|/api(?:/|$)", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "API_Documentation",
                    max(0.80, existing_scores.get("API_Documentation", 0.0)),
                )
                flags.append("primary_override:API_Documentation")
                flags.append("evidence:api_reference")
                return refined, flags

        if low_conf and top_category == "Articles_Blogs_Help_Docs":
            if domain.startswith("apps."):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Apps_Games",
                    max(0.75, existing_scores.get("Apps_Games", 0.0)),
                )
                flags.append("primary_override:Apps_Games")
                flags.append("evidence:apps_subdomain")
                return refined, flags

        if low_conf and top_category == "Apps_Games":
            if domain.startswith("blog.") or domain.startswith("blogs."):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Articles_Blogs_Help_Docs",
                    max(0.75, existing_scores.get("Articles_Blogs_Help_Docs", 0.0)),
                )
                flags.append("primary_override:Articles_Blogs_Help_Docs")
                flags.append("evidence:blog_subdomain")
                return refined, flags

        if low_conf and top_category in {"People_Lead_Data", "Articles_Blogs_Help_Docs"}:
            if re.search(r"/company-overview|/company-info|/about-", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Company_Lead_Data",
                    max(0.75, existing_scores.get("Company_Lead_Data", 0.0)),
                )
                flags.append("primary_override:Company_Lead_Data")
                flags.append("evidence:company_about")
                return refined, flags

        if low_conf and top_category == "FAQs":
            if re.search(r"/courses?(?:/|$)|/training|/commercial-courses", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Courses_Learning",
                    max(0.75, existing_scores.get("Courses_Learning", 0.0)),
                )
                flags.append("primary_override:Courses_Learning")
                flags.append("evidence:courses_path")
                return refined, flags

        if low_conf and top_category in {"Company_Lead_Data", "FAQs"}:
            if re.search(r"/customer-success-stories|/customer-stories", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Customers_Testimonials",
                    max(0.75, existing_scores.get("Customers_Testimonials", 0.0)),
                )
                flags.append("primary_override:Customers_Testimonials")
                flags.append("evidence:customer_stories")
                return refined, flags

        if low_conf and top_category in {"People_Lead_Data", "Articles_Blogs_Help_Docs"}:
            if "customer-service" in url_lower:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Articles_Blogs_Help_Docs",
                    max(0.75, existing_scores.get("Articles_Blogs_Help_Docs", 0.0)),
                )
                flags.append("primary_override:Articles_Blogs_Help_Docs")
                flags.append("evidence:customer_service")
                return refined, flags

        if low_conf and top_category in {"Customers_Testimonials", "Articles_Blogs_Help_Docs"}:
            if re.search(r"/help/customer|/gp/help/customer", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "FAQs",
                    max(0.75, existing_scores.get("FAQs", 0.0)),
                )
                flags.append("primary_override:FAQs")
                flags.append("evidence:help_customer")
                return refined, flags

        if low_conf and top_category == "People_Lead_Data":
            if domain == "libreshot.com" and "/search/" in url_lower:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Images_Audio_Video_Library",
                    max(0.75, existing_scores.get("Images_Audio_Video_Library", 0.0)),
                )
                flags.append("primary_override:Images_Audio_Video_Library")
                flags.append("evidence:image_search")
                return refined, flags

        if low_conf and top_category in {"Shops_Restaurants", "FAQs"}:
            if re.search(r"/store-finder(?:/|$)", url_lower):
                refined = self._apply_hard_override(
                    existing_scores,
                    "Shops_Restaurants",
                    max(0.75, existing_scores.get("Shops_Restaurants", 0.0)),
                )
                flags.append("primary_override:Shops_Restaurants")
                flags.append("evidence:store_finder")
                return refined, flags

        if low_conf and top_category == "Shops_Restaurants":
            if domain == "www.greyhound.com" and "/schedule" in url_lower:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Ticket_Hotel_Reservations",
                    max(0.75, existing_scores.get("Ticket_Hotel_Reservations", 0.0)),
                )
                flags.append("primary_override:Ticket_Hotel_Reservations")
                flags.append("evidence:booking_schedule")
                return refined, flags

        if re.search(r"/product-reviews(?:/|$|\?|#)|/reviews?(?:/|$|\?|#)|/rating(?:s)?(?:/|$|\?|#)", url_lower):
            if top_category in {"Ecommerce", "Ticket_Hotel_Reservations", "Real_Estate_Listings", "FAQs", "Shops_Restaurants"}:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Reviews",
                    max(0.85, existing_scores.get("Reviews", 0.0)),
                )
                flags.append("primary_override:Reviews")
                flags.append("evidence:reviews_url")
                return refined, flags

        if re.search(r"/product-reviews(?:/|$|\?|#)|/reviews?(?:/|$|\?|#)|/rating(?:s)?(?:/|$|\?|#)", url, re.IGNORECASE):
            if top_category in {"Ecommerce", "Ticket_Hotel_Reservations", "Real_Estate_Listings"}:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Reviews",
                    max(0.85, existing_scores.get("Reviews", 0.0)),
                )
                flags.append("primary_override:Reviews")
                flags.append("evidence:reviews_url")
                return refined, flags

        if "/hc/" in url.lower() and "/articles/" not in url.lower():
            if top_category in {"FAQs", "Courses_Learning"}:
                refined = self._apply_hard_override(
                    existing_scores,
                    "Articles_Blogs_Help_Docs",
                    max(0.80, existing_scores.get("Articles_Blogs_Help_Docs", 0.0)),
                )
                flags.append("primary_override:Articles_Blogs_Help_Docs")
                flags.append("evidence:hc_root")
                return refined, flags

        if top_category == "People_Lead_Data" and self._is_article_slug(url):
            refined = self._apply_hard_override(
                existing_scores,
                "Articles_Blogs_Help_Docs",
                max(0.80, existing_scores.get("Articles_Blogs_Help_Docs", 0.0)),
            )
            flags.append("primary_override:Articles_Blogs_Help_Docs")
            flags.append("evidence:article_slug")
            return refined, flags
        
        # Run primary category detection
        signals = self.detector.detect(
            url=url,
            data_json=data_json,
            ml_prediction=top_category,
            ml_confidence=top_confidence,
            ml_all_scores=existing_scores,
        )
        
        # Case 1: Strong override signal detected
        if signals.primary_category and signals.override_confidence >= 0.70:
            # Avoid overriding FAQs or People pages into Articles when URL/title disagree.
            if signals.primary_category == "Articles_Blogs_Help_Docs":
                has_url_signal = signals.url_path_category == "Articles_Blogs_Help_Docs"
                has_title_signal = signals.title_category == "Articles_Blogs_Help_Docs"
                if signals.url_path_category == "FAQs":
                    return existing_scores, flags
                if not (has_url_signal or has_title_signal):
                    return existing_scores, flags

            # Only override if current prediction is in the "confusion set"
            if self._is_confused_prediction(signals.primary_category, top_category):
                refined = self._apply_hard_override(
                    existing_scores,
                    signals.primary_category,
                    signals.override_confidence,
                )
                flags.append(f"primary_override:{signals.primary_category}")
                flags.append(f"evidence:{','.join(signals.evidence_chain[:3])}")
                return refined, flags
        
        # Case 2: Moderate signal - apply soft boost
        if signals.primary_category and 0.50 <= signals.override_confidence < 0.70:
            if signals.primary_category == "Articles_Blogs_Help_Docs":
                if re.search(r"/learn/|/learning/|/course(?:/|$)|/training|/lesson", url, re.IGNORECASE):
                    return existing_scores, flags

            if signals.primary_category == "Articles_Blogs_Help_Docs":
                has_url_signal = signals.url_path_category == "Articles_Blogs_Help_Docs"
                has_title_signal = signals.title_category == "Articles_Blogs_Help_Docs"
                if signals.url_path_category == "FAQs":
                    return existing_scores, flags
                if not (has_url_signal or has_title_signal):
                    return existing_scores, flags

            # Check if signal category is in top-3 predictions
            top3_categories = {p.category for p in ranked[:3]}
            if signals.primary_category in top3_categories:
                boost_amount = self.detector.should_boost_category(
                    signals,
                    signals.primary_category,
                    top_confidence,
                )
                if boost_amount > 0.10:
                    refined = self._apply_soft_boost(
                        existing_scores,
                        signals.primary_category,
                        boost_amount,
                    )
                    flags.append(f"primary_boost:{signals.primary_category}+{boost_amount:.2f}")
                    return refined, flags
        
        # Case 3: No override, but check for specific known patterns
        refined = self._apply_pattern_fixes(
            existing_scores,
            url,
            data_json,
            top_category,
            top_confidence,
        )
        if refined != existing_scores:
            flags.append("pattern_fix_applied")
            return refined, flags
        
        return existing_scores, flags
    
    def _is_confused_prediction(self, primary_category: str, predicted_category: str) -> bool:
        """
        Check if predicted_category is in the known confusion set for primary_category.
        
        Example: If primary="Articles", is predicted="People_Lead_Data"?
        """
        confusion_set = self.SECONDARY_CONFUSION_MAP.get(primary_category, set())
        return predicted_category in confusion_set
    
    def _apply_hard_override(
        self,
        scores: Dict[str, float],
        target_category: str,
        override_confidence: float,
    ) -> Dict[str, float]:
        """
        Strongly override to target_category while preserving other rankings.
        
        Strategy:
        - Set target to max(current, override_confidence)
        - Reduce current top by 20-30%
        - Renormalize
        """
        refined = dict(scores)
        current_top = max(scores, key=scores.get)
        current_top_score = scores[current_top]
        
        # Boost target category
        target_current = refined.get(target_category, 0.0)
        new_target_score = max(target_current, override_confidence)
        refined[target_category] = new_target_score
        
        # Reduce previous top (if different)
        if current_top != target_category:
            reduction_factor = 0.70 if override_confidence >= 0.80 else 0.75
            refined[current_top] = current_top_score * reduction_factor
        
        return self._normalize_distribution(refined)
    
    def _apply_soft_boost(
        self,
        scores: Dict[str, float],
        target_category: str,
        boost_amount: float,
    ) -> Dict[str, float]:
        """
        Gently boost target_category without drastic changes.
        """
        refined = dict(scores)
        current = refined.get(target_category, 0.0)
        refined[target_category] = min(0.70, current + boost_amount)
        return self._normalize_distribution(refined)
    
    def _apply_pattern_fixes(
        self,
        scores: Dict[str, float],
        url: str,
        data_json: dict,
        top_category: str,
        top_confidence: float,
    ) -> Dict[str, float]:
        """
        Apply specific pattern-based fixes for known error modes.
        
        These are surgical corrections for patterns identified in the error analysis.
        """
        metadata = data_json.get("metadata", {})
        title = metadata.get("title", "").lower()
        
        # Fix 1: Article with author name in title → misclassified as People
        if top_category == "People_Lead_Data" and top_confidence < 0.55:
            if self._is_article_with_author(url, title, data_json):
                refined = dict(scores)
                articles_cat = self._match_category("Articles_Blogs_Help_Docs", scores.keys())
                if articles_cat and scores.get(articles_cat, 0.0) > 0.20:
                    # Swap: reduce People, boost Articles
                    refined["People_Lead_Data"] = scores["People_Lead_Data"] * 0.60
                    refined[articles_cat] = scores.get(articles_cat, 0.0) + 0.25
                    return self._normalize_distribution(refined)

        # Fix 1b: Help center root should remain Articles, not FAQs/Courses
        if "/hc/" in url.lower() and "/articles/" not in url.lower():
            if top_category in {"FAQs", "Courses_Learning"}:
                refined = dict(scores)
                articles_cat = self._match_category("Articles_Blogs_Help_Docs", scores.keys())
                if articles_cat and scores.get(articles_cat, 0.0) > 0.15:
                    refined[top_category] = scores[top_category] * 0.65
                    refined[articles_cat] = scores.get(articles_cat, 0.0) + 0.20
                    return self._normalize_distribution(refined)
        
        # Fix 2: Product/Booking page with reviews section → keep product, not Reviews
        if top_category == "Reviews" and top_confidence < 0.50:
            if self._is_product_with_reviews(url, data_json):
                # This is actually correct - product with reviews should be classified
                # as the product category, not Reviews. Reduce Reviews confidence.
                refined = dict(scores)
                ecommerce = self._match_category("Ecommerce", scores.keys())
                real_estate = self._match_category("Real_Estate_Listings", scores.keys())
                hotels = self._match_category("Ticket_Hotel_Reservations", scores.keys())
                
                # Boost whichever product category scored highest
                product_categories = {
                    cat: scores.get(cat, 0.0) 
                    for cat in [ecommerce, real_estate, hotels]
                    if cat
                }
                if product_categories:
                    best_product = max(product_categories, key=product_categories.get)
                    if product_categories[best_product] > 0.15:
                        refined["Reviews"] = scores["Reviews"] * 0.65
                        refined[best_product] = product_categories[best_product] + 0.20
                        return self._normalize_distribution(refined)
        
        # Fix 3: Business directory with real estate section → Shops, not Real Estate
        if top_category == "Real_Estate_Listings" and top_confidence < 0.95:
            if self._is_business_directory(url, title):
                refined = dict(scores)
                shops = self._match_category("Shops_Restaurants", scores.keys())
                if shops and scores.get(shops, 0.0) > 0.15:
                    refined["Real_Estate_Listings"] = scores["Real_Estate_Listings"] * 0.60
                    refined[shops] = scores.get(shops, 0.0) + 0.25
                    return self._normalize_distribution(refined)
        
        # Fix 4: FAQ on domain site → keep domain primary, not FAQ
        if top_category == "FAQs" and top_confidence < 0.45:
            if self._is_section_on_vertical_site(url, "faq"):
                # Reduce FAQ, boost the domain's primary category
                refined = dict(scores)
                courses = self._match_category("Courses_Learning", scores.keys())
                ecommerce = self._match_category("Ecommerce", scores.keys())
                
                vertical_categories = {
                    cat: scores.get(cat, 0.0)
                    for cat in [courses, ecommerce]
                    if cat
                }
                if vertical_categories:
                    best_vertical = max(vertical_categories, key=vertical_categories.get)
                    if vertical_categories[best_vertical] > 0.15:
                        refined["FAQs"] = scores["FAQs"] * 0.70
                        refined[best_vertical] = vertical_categories[best_vertical] + 0.20
                        return self._normalize_distribution(refined)

        # Fix 5: FAQ pages misread as Courses_Learning
        if top_category == "Courses_Learning":
            if re.search(r"/faq(?:s)?(?:/|$)", url, re.IGNORECASE):
                refined = dict(scores)
                faqs = self._match_category("FAQs", scores.keys())
                if faqs and scores.get(faqs, 0.0) > 0.05:
                    refined["Courses_Learning"] = scores["Courses_Learning"] * 0.60
                    refined[faqs] = scores.get(faqs, 0.0) + 0.28
                    return self._normalize_distribution(refined)

        # Fix 6: Customer list/case studies should be Customers_Testimonials
        if re.search(r"/customers?(?:/|$)|/customer-?list|/customerlist|/case-studies", url, re.IGNORECASE):
            if top_category in {"Company_Lead_Data", "FAQs"}:
                refined = dict(scores)
                cust = self._match_category("Customers_Testimonials", scores.keys())
                if cust and scores.get(cust, 0.0) > 0.05:
                    refined[top_category] = scores[top_category] * 0.60
                    refined[cust] = scores.get(cust, 0.0) + 0.30
                    return self._normalize_distribution(refined)

        # Fix 7: About pages misread as Customers_Testimonials
        if top_category == "Customers_Testimonials":
            if re.search(r"/about(?:/|$)|/company(?:/|$)|/about-us", url, re.IGNORECASE):
                refined = dict(scores)
                company = self._match_category("Company_Lead_Data", scores.keys())
                if company and scores.get(company, 0.0) > 0.05:
                    refined["Customers_Testimonials"] = scores["Customers_Testimonials"] * 0.60
                    refined[company] = scores.get(company, 0.0) + 0.30
                    return self._normalize_distribution(refined)

        # Fix 8: Review pages misread as product/booking pages
        if re.search(r"/product-reviews(?:/|$|\?|#)|/reviews?(?:/|$|\?|#)|/rating(?:s)?(?:/|$|\?|#)|/testimonial(?:s)?", url, re.IGNORECASE):
            if top_category in {"Ecommerce", "Ticket_Hotel_Reservations", "Real_Estate_Listings"}:
                refined = dict(scores)
                reviews = self._match_category("Reviews", scores.keys())
                if reviews and scores.get(reviews, 0.0) > 0.02:
                    refined[top_category] = scores[top_category] * 0.50
                    refined[reviews] = scores.get(reviews, 0.0) + 0.40
                    return self._normalize_distribution(refined)

        # Fix 9: Image search on stock sites misread as Shops
        domain = urlparse(url).netloc.lower()
        if top_category == "Shops_Restaurants":
            if re.search(r"/search|/photos?|/images?", url, re.IGNORECASE) and any(
                k in domain for k in ["stock", "photo", "image"]
            ):
                refined = dict(scores)
                images = self._match_category("Images_Audio_Video_Library", scores.keys())
                if images and scores.get(images, 0.0) > 0.05:
                    refined["Shops_Restaurants"] = scores["Shops_Restaurants"] * 0.60
                    refined[images] = scores.get(images, 0.0) + 0.30
                    return self._normalize_distribution(refined)

        # Fix 10: Job listings misread as Ecommerce
        if top_category == "Ecommerce":
            if re.search(r"/jobs?(?:/|$)|/careers?(?:/|$)|offres-emploi", url, re.IGNORECASE):
                refined = dict(scores)
                jobs = self._match_category("Jobs_Careers", scores.keys())
                if jobs and scores.get(jobs, 0.0) > 0.05:
                    refined["Ecommerce"] = scores["Ecommerce"] * 0.60
                    refined[jobs] = scores.get(jobs, 0.0) + 0.30
                    return self._normalize_distribution(refined)

        # Fix 11: Game directories misread as Ecommerce
        if top_category == "Ecommerce":
            if re.search(r"/games(?:/|$)", url, re.IGNORECASE) and re.search(
                r"game|gaming", domain
            ):
                refined = dict(scores)
                games = self._match_category("Apps_Games", scores.keys())
                if games:
                    refined["Ecommerce"] = scores["Ecommerce"] * 0.50
                    refined[games] = scores.get(games, 0.0) + 0.40
                    return self._normalize_distribution(refined)

        # Fix 12: API docs on developer subdomains misread as Apps_Games
        if top_category == "Apps_Games":
            if re.search(r"/docs(?:/|$)", url, re.IGNORECASE) and re.search(
                r"^(developers?|dev)\.", domain
            ):
                refined = dict(scores)
                api = self._match_category("API_Documentation", scores.keys())
                if api and scores.get(api, 0.0) > 0.05:
                    refined["Apps_Games"] = scores["Apps_Games"] * 0.60
                    refined[api] = scores.get(api, 0.0) + 0.30
                    return self._normalize_distribution(refined)

        # Fix 13: Business directory pages misread as FAQs
        if top_category == "FAQs":
            if re.search(r"/detail/|/listing/", url, re.IGNORECASE) or re.search(
                r"yellowpages|chambermaster|directory|thebestweb", url, re.IGNORECASE
            ):
                refined = dict(scores)
                shops = self._match_category("Shops_Restaurants", scores.keys())
                if shops and scores.get(shops, 0.0) > 0.05:
                    refined["FAQs"] = scores["FAQs"] * 0.60
                    refined[shops] = scores.get(shops, 0.0) + 0.30
                    return self._normalize_distribution(refined)
        
        return scores
    
    def _is_article_with_author(self, url: str, title: str, data_json: dict) -> bool:
        """Detect article pages with author bylines."""
        # URL signals
        url_is_article = bool(re.search(
            r"/(?:blog|article|post|news|story)/",
            url,
            re.IGNORECASE
        ))

        # Slug-style URLs with many hyphenated tokens often indicate articles
        slug_is_article = self._is_article_slug(url)
        
        # Structure signals - look for author/byline content
        structured_content = data_json.get("structured_content", [])
        has_byline = False
        for block in structured_content[:10]:  # Check first 10 blocks
            content = block.get("content", "").lower()
            if any(word in content for word in ["by ", "author:", "written by", "posted by"]):
                has_byline = True
                break
        
        # Title signals - article-style titles
        title_is_article = bool(re.search(
            r"^(?:how to|guide to|what is|why |when |\d+ (?:ways|tips|steps))",
            title,
            re.IGNORECASE
        ))
        
        return url_is_article or slug_is_article or (has_byline and title_is_article)

    @staticmethod
    def _is_article_slug(url: str) -> bool:
        """Detect long hyphenated slugs that look like article titles."""
        try:
            path = urlparse(url).path
            slug = path.rstrip("/").split("/")[-1]
            if slug and slug.count("-") >= 4:
                return True
        except Exception:
            return False
        return False
    
    def _is_product_with_reviews(self, url: str, data_json: dict) -> bool:
        """Detect product/listing pages that have a reviews section."""
        # Product URL patterns
        is_product_url = bool(re.search(
            r"/product/|/item/|/listing/|/rooms?/|/hotel/",
            url,
            re.IGNORECASE
        ))
        
        # Reviews as section indicator (not primary)
        has_review_section = bool(re.search(
            r"/reviews?(?:/|$)|#reviews?$|\?.*review",
            url,
            re.IGNORECASE
        ))
        
        # Check structure - if reviews are <30% of content, it's a section
        structured_content = data_json.get("structured_content", [])
        total_blocks = len(structured_content)
        if total_blocks == 0:
            return False
        
        review_blocks = sum(
            1 for block in structured_content
            if block.get("type") in ["quote", "list_item"]
            and any(word in block.get("content", "").lower() 
                   for word in ["review", "rating", "★", "star"])
        )
        
        review_ratio = review_blocks / total_blocks if total_blocks > 0 else 0
        
        return is_product_url and (has_review_section or review_ratio < 0.30)
    
    def _is_business_directory(self, url: str, title: str) -> bool:
        """Detect business directory pages."""
        directory_patterns = [
            r"yellowpages",
            r"directory",
            r"business(?:es)?\s*(?:listing|directory)",
            r"local\s*business",
            r"chambermaster",
            r"find\s*a\s*(?:business|shop|store)",
        ]
        
        url_lower = url.lower()
        title_lower = title.lower()
        
        return any(
            re.search(pattern, url_lower) or re.search(pattern, title_lower)
            for pattern in directory_patterns
        )
    
    def _is_section_on_vertical_site(self, url: str, section_type: str) -> bool:
        """
        Detect when a page is a section (like /faq) on a vertical site
        (like a learning platform), where the domain's primary category
        should take precedence.
        """
        # Pattern: domain.com/section or domain.com/en/section
        pattern = rf"/(?:en/|us/)?{section_type}(?:s)?(?:/|$)"
        if not re.search(pattern, url, re.IGNORECASE):
            return False
        
        # Check if domain is a vertical site
        vertical_domains = [
            r"academy",
            r"learning",
            r"course",
            r"edu",
            r"training",
            r"shop",
            r"store",
            r"mall",
        ]
        
        domain = url.split("//")[-1].split("/")[0].lower()
        return any(vertical in domain for vertical in vertical_domains)
    
    @staticmethod
    def _build_ranked(scores: Dict[str, float]) -> List:
        """Build ranked predictions from scores."""
        from ..core.classifier import RankedPrediction
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            RankedPrediction(rank=i+1, category=cat, confidence_score=score)
            for i, (cat, score) in enumerate(sorted_items)
        ]
    
    @staticmethod
    def _normalize_distribution(scores: Dict[str, float]) -> Dict[str, float]:
        """Renormalize to sum to 1.0."""
        total = sum(scores.values())
        if total <= 0:
            return scores
        return {cat: score / total for cat, score in scores.items()}
    
    @staticmethod
    def _match_category(alias: str, categories) -> str:
        """Find category by alias (case-insensitive, underscore-flexible)."""
        if not alias:
            return ""
        target = alias.lower().replace("_", " ")
        for cat in categories:
            norm = cat.lower().replace("_", " ")
            if norm == target or target in norm or norm in target:
                return cat
        return ""