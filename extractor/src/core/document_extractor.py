"""Main document extractor orchestrator."""
from typing import Dict, Any, List, Optional
import re
from pathlib import Path

from .html_cleaner import HTMLCleaner
from .content_parser import ContentParser, ContentBlock, ContentType


class DocumentExtractor:
    """Orchestrates the complete document extraction process."""
    
    def __init__(self, html_content: str, url: str = "", file_id: str = ""):
        self.html_content = html_content
        self.url = url
        self.file_id = file_id
        self.cleaner = HTMLCleaner(html_content)
        self.parser = None
        self.metadata = {}
    
    def extract(self) -> Dict[str, Any]:
        """Extract all content from the document."""
        # Clean the HTML
        cleaned_soup = self.cleaner.clean()
        
        # Parse content
        self.parser = ContentParser(cleaned_soup)
        content_blocks = self.parser.parse()
        
        # Extract metadata
        self._extract_metadata()
        
        # Build full text
        full_text = self._build_full_text(content_blocks)
        
        return {
            'metadata': self.metadata,
            'full_text': full_text,
            'structured_content': [block.to_dict() for block in content_blocks],
            'statistics': self._generate_statistics(content_blocks),
            'cleaning_stats': self.cleaner.get_stats()
        }
    
    def _extract_metadata(self):
        """Extract page metadata from original HTML."""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(self.html_content, 'html.parser')
        
        # Title
        title_tag = soup.find('title')
        if title_tag:
            self.metadata['title'] = title_tag.get_text(strip=True)
        
        # Description
        desc = soup.find('meta', {'name': 'description'})
        if desc:
            self.metadata['description'] = desc.get('content', '')
        
        # Canonical URL (use provided URL if available)
        if self.url:
            self.metadata['source_url'] = self.url
        else:
            canonical = soup.find('link', {'rel': 'canonical'})
            if canonical:
                self.metadata['canonical_url'] = canonical.get('href', '')
        
        # Language
        html_tag = soup.find('html')
        if html_tag and html_tag.get('lang'):
            self.metadata['language'] = html_tag.get('lang')
        
        # File ID
        if self.file_id:
            self.metadata['file_id'] = self.file_id
    
    def _build_full_text(self, content_blocks: List[ContentBlock]) -> str:
        """Build complete readable text from all blocks."""
        text_parts = []
        
        for block in content_blocks:
            if block.type == ContentType.HEADING:
                text_parts.append(f"\n\n{'#' * block.level} {block.content}\n")
            
            elif block.type == ContentType.PARAGRAPH:
                text_parts.append(f"{block.content}\n\n")
            
            elif block.type == ContentType.LIST:
                for item in block.items:
                    text_parts.append(f"• {item}\n")
                text_parts.append("\n")
            
            elif block.type == ContentType.TABLE:
                text_parts.append(f"{block.content}\n\n")
            
            elif block.type == ContentType.CODE:
                text_parts.append(f"\n```{block.language or ''}\n{block.content}\n```\n\n")
            
            elif block.type in [ContentType.QUOTE, ContentType.NOTE, ContentType.WARNING]:
                text_parts.append(f"[{block.type.value.upper()}]: {block.content}\n\n")
            
            elif block.type == ContentType.INLINE:
                text_parts.append(f"{block.content} ")
            
            else:
                text_parts.append(f"{block.content}\n\n")
        
        full_text = ''.join(text_parts)
        # Clean up excessive whitespace
        full_text = re.sub(r'\n{3,}', '\n\n', full_text)
        return full_text.strip()
    
    def _generate_statistics(self, content_blocks: List[ContentBlock]) -> Dict:
        """Generate extraction statistics."""
        stats = {
            'total_blocks': len(content_blocks),
            'block_types': {},
            'total_words': 0,
            'total_chars': 0
        }
        
        for block in content_blocks:
            block_type = block.type.value
            stats['block_types'][block_type] = stats['block_types'].get(block_type, 0) + 1
            
            if block.content:
                stats['total_words'] += len(block.content.split())
                stats['total_chars'] += len(block.content)
        
        return stats