"""Content parser for extracting structured information."""
from bs4 import BeautifulSoup, Tag, NavigableString, Comment
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum
import re


class ContentType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    LIST_ITEM = "list_item"
    TABLE = "table"
    TABLE_ROW = "table_row"
    TABLE_CELL = "table_cell"
    CODE = "code"
    INLINE = "inline"
    QUOTE = "quote"
    NOTE = "note"
    WARNING = "warning"


@dataclass
class ContentBlock:
    """Represents a single block of extracted content."""
    type: ContentType
    content: str
    level: Optional[int] = None
    items: Optional[List[str]] = None
    rows: Optional[List[List[str]]] = None
    language: Optional[str] = None
    hierarchy_level: int = 0

    def to_dict(self) -> Dict:
        result = {'type': self.type.value}
        if self.content:
            result['content'] = self.content
        if self.level is not None:
            result['level'] = self.level
        if self.items:
            result['items'] = self.items
        if self.rows:
            result['rows'] = self.rows
        if self.language:
            result['language'] = self.language
        if self.hierarchy_level:
            result['hierarchy_level'] = self.hierarchy_level
        return result


class ContentParser:
    """Parses HTML content into structured blocks."""

    def __init__(self, soup: BeautifulSoup):
        self.soup = soup
        self.content_blocks: List[ContentBlock] = []
        self.processed_elements = set()

    def parse(self) -> List[ContentBlock]:
        """Parse content into structured blocks."""
        main_content = self._find_main_content()
        if not main_content:
            return []
        self._traverse_and_extract(main_content)
        return self.content_blocks

    def _find_main_content(self) -> Optional[Tag]:
        """Find the main content container."""
        selectors = [
            'main', '[role="main"]',
            '#all-stories', '.bodyContent', '#site-content',
            '.main-content', '.content', '#content',
            '.documentation', '.docs-content', '.rm-Article',
            '.rm-Markdown', '.markdown-body', '.prose',
            '.content-body', '.page-content',
            'article'
        ]

        articles = self.soup.find_all('article')
        if len(articles) > 1:
            for article in articles:
                parent = article.parent
                while isinstance(parent, Tag):
                    if len(parent.find_all('article')) > 1 and parent.get_text(strip=True):
                        return parent
                    parent = parent.parent

        for selector in selectors:
            element = self.soup.select_one(selector)
            if element and element.get_text(strip=True):
                return element
        body = self.soup.find('body')
        return body if body else self.soup

    def _traverse_and_extract(self, element: Tag, hierarchy_level: int = 0):
        """Recursively traverse DOM and extract content."""
        if not isinstance(element, Tag):
            if isinstance(element, Comment):
                return
            if isinstance(element, NavigableString) and element.strip():
                self._add_inline_block(element.strip(), hierarchy_level)
            return

        # Prevent duplicate processing
        element_id = id(element)
        if element_id in self.processed_elements:
            return
        self.processed_elements.add(element_id)

        tag_name = element.name.lower() if element.name else ''

        if tag_name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            self._extract_heading(element, hierarchy_level)

        elif tag_name == 'p':
            self._extract_paragraph(element, hierarchy_level)

        elif tag_name in ['ul', 'ol']:
            self._extract_list(element, hierarchy_level)
            for desc in element.descendants:
                self.processed_elements.add(id(desc))

        elif tag_name == 'table':
            self._extract_table(element, hierarchy_level)

        elif tag_name in ['pre', 'code']:
            self._extract_code(element, hierarchy_level)

        elif tag_name == 'blockquote':
            self._extract_quote(element, hierarchy_level)

        elif tag_name in ['div', 'section', 'article', 'span', 'a', 'strong', 'em', 'b', 'i']:
            # Check for special note/warning blocks
            self._extract_special_blocks(element, hierarchy_level)
            for child in element.children:
                self._traverse_and_extract(child, hierarchy_level + 1)

        else:
            for child in element.children:
                self._traverse_and_extract(child, hierarchy_level + 1)

    def _add_inline_block(self, text: str, hierarchy_level: int):
        """Add inline text block."""
        if not text or len(text.strip()) < 2:
            return
        if self.content_blocks and self.content_blocks[-1].type == ContentType.INLINE:
            self.content_blocks[-1].content += f" {text.strip()}"
        else:
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.INLINE,
                    content=text.strip(),
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_heading(self, element: Tag, hierarchy_level: int):
        """Extract heading with level."""
        level = int(element.name[1])
        text = element.get_text(separator=' ', strip=True)
        if text:
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.HEADING,
                    content=text,
                    level=level,
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_paragraph(self, element: Tag, hierarchy_level: int):
        """Extract paragraph content."""
        text = element.get_text(separator=' ', strip=True)
        if text and len(text) > 2:
            text = re.sub(r' +', ' ', text).strip()
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.PARAGRAPH,
                    content=text,
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_list(self, element: Tag, hierarchy_level: int):
        """Extract list with all items."""
        items = []
        for li in element.find_all('li', recursive=False):
            # separator=' ' + re.sub: same link-text spacing fix as paragraph
            item_text = re.sub(r' +', ' ', li.get_text(separator=' ', strip=True))
            if item_text:
                items.append(item_text)
        if items:
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.LIST,
                    content='\n'.join(items),
                    items=items,
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_table(self, element: Tag, hierarchy_level: int):
        """Extract table with all rows and cells."""
        rows = []
        headers = []

        thead = element.find('thead')
        if thead:
            for th in thead.find_all('th'):
                headers.append(th.get_text(strip=True))

        tbody = element.find('tbody') or element
        for tr in tbody.find_all('tr'):
            row = []
            for td in tr.find_all('td'):
                row.append(td.get_text(strip=True))
            if row:
                rows.append(row)

        if rows or headers:
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.TABLE,
                    content=self._format_table(headers, rows),
                    rows=[headers] + rows if headers else rows,
                    hierarchy_level=hierarchy_level
                )
            )

    def _format_table(self, headers: List[str], rows: List[List[str]]) -> str:
        """Format table as readable text."""
        lines = []
        if headers:
            lines.append(' | '.join(headers))
            lines.append('-' * 50)
        for row in rows:
            lines.append(' | '.join(row))
        return '\n'.join(lines)

    def _extract_code(self, element: Tag, hierarchy_level: int):
        """Extract code block with language detection."""
        code_text = element.get_text()
        language = None
        # class is preserved on pre/code by HTMLCleaner._clean_attributes()
        for cls in element.get('class', []):
            if cls.startswith('language-') or cls.startswith('lang-'):
                language = cls.split('-')[-1]
                break
        if code_text.strip():
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.CODE,
                    content=code_text,
                    language=language,
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_quote(self, element: Tag, hierarchy_level: int):
        """Extract blockquote."""
        text = element.get_text(separator=' ', strip=True)
        if text:
            self.content_blocks.append(
                ContentBlock(
                    type=ContentType.QUOTE,
                    content=text,
                    hierarchy_level=hierarchy_level
                )
            )

    def _extract_special_blocks(self, element: Tag, hierarchy_level: int):
        """Extract notes, warnings, and other special blocks."""
        classes = ' '.join(element.get('class', [])).lower()

        if 'note' in classes or 'info' in classes or 'tip' in classes:
            text = element.get_text(strip=True)
            if text:
                self.content_blocks.append(
                    ContentBlock(
                        type=ContentType.NOTE,
                        content=text,
                        hierarchy_level=hierarchy_level
                    )
                )
        elif 'warning' in classes or 'error' in classes:
            text = element.get_text(strip=True)
            if text:
                self.content_blocks.append(
                    ContentBlock(
                        type=ContentType.WARNING,
                        content=text,
                        hierarchy_level=hierarchy_level
                    )
                )