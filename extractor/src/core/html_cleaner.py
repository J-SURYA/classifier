"""HTML cleaner and preprocessor for content extraction."""
from bs4 import BeautifulSoup, Tag, NavigableString, Comment
import re
from typing import Optional

from ..config import Config


class HTMLCleaner:
    """Cleans HTML by removing noise while preserving meaningful content."""

    # Tags that can be safely removed entirely
    SAFE_REMOVE_TAGS = {
        'script', 'style', 'noscript', 'iframe', 'canvas',
        'video', 'audio', 'source', 'track', 'object', 'embed',
        'form', 'input', 'button', 'select', 'option', 'textarea',
        'fieldset', 'legend', 'datalist', 'keygen', 'output',
        'applet', 'param', 'meta', 'link'
    }

    # SVG tags (remove if no text content)
    SVG_TAGS = {'svg', 'path', 'circle', 'rect', 'line', 'polygon',
                'g', 'defs', 'use', 'symbol', 'clipPath', 'mask'}

    # Conditional tags - preserve text but remove structure
    CONDITIONAL_TAGS = {'nav', 'header', 'footer', 'aside'}

    CLASS_PRESERVE_TAGS = ('pre', 'code', 'div', 'section', 'span', 'aside')

    FOOTER_PATTERNS = [
        '[class*="feedback"]',    '[class*="next-steps"]',
        '[class*="UpdatedAt"]',   '[class*="last-updated"]',
        '[class*="page-feedback"]', '[class*="suggest-edit"]',
        '[class*="pagination"]',  '[class*="breadcrumb"]',
    ]

    def __init__(self, html_content: str):
        self.soup = BeautifulSoup(html_content, 'html.parser')
        self.stats = {'removed_elements': 0, 'preserved_elements': 0}

    def clean(self) -> BeautifulSoup:
        """Apply all cleaning operations in order."""
        self._remove_comments()          # NEW: strip HTML comment nodes first
        self._remove_safe_tags()
        self._clean_conditional_tags()
        self._clean_attributes()
        self._remove_empty_elements()
        return self.soup
    
    def _remove_comments(self):
        """Strip all HTML comment nodes from the parse tree."""
        for comment in self.soup.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()
            self.stats['removed_elements'] += 1

    def _remove_safe_tags(self):
        """Remove tags with no informational value, then footer chrome."""
        for tag in self.SAFE_REMOVE_TAGS:
            for element in self.soup.find_all(tag):
                element.decompose()
                self.stats['removed_elements'] += 1

        for selector in self.FOOTER_PATTERNS:
            for el in self.soup.select(selector):
                if el.parent:
                    el.decompose()
                    self.stats['removed_elements'] += 1

    def _clean_conditional_tags(self):
        """Handle nav, header, footer, aside - preserve text."""
        for tag in self.CONDITIONAL_TAGS:
            for element in self.soup.find_all(tag):
                text = element.get_text(strip=True)
                if text and len(text) > Config.MIN_TEXT_LENGTH:
                    # Convert to div but preserve content
                    new_div = self.soup.new_tag('div')
                    new_div['class'] = ['extracted-navigation']
                    for child in element.children:
                        new_div.append(child)
                    element.replace_with(new_div)
                    self.stats['preserved_elements'] += 1
                else:
                    element.decompose()
                    self.stats['removed_elements'] += 1

    def _clean_attributes(self):
        """Remove unnecessary attributes, preserving class on elements that need it for downstream detection."""
        for element in self.soup.find_all():
            if element.name in self.CLASS_PRESERVE_TAGS:
                essential_attrs = ['id', 'href', 'class']
            else:
                essential_attrs = ['id', 'href']
            attrs_to_remove = [
                attr for attr in element.attrs if attr not in essential_attrs
            ]
            for attr in attrs_to_remove:
                del element[attr]

    def _remove_empty_elements(self):
        """Remove elements with no meaningful content."""
        for element in self.soup.find_all():
            if element.name in ('pre', 'code'):
                continue
            if element.find(['pre', 'code']):
                continue
            text = element.get_text(strip=True)
            if not text and not element.find_all(['img', 'br', 'hr']):
                element.decompose()
                self.stats['removed_elements'] += 1
    
    def get_stats(self) -> dict:
        """Return cleaning statistics."""
        return self.stats