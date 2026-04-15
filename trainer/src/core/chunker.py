"""Text chunking utility for long documents."""
import numpy as np
from typing import List, Tuple


class TextChunker:
    """Splits long texts into overlapping chunks for embedding."""
    
    def __init__(self, chunk_size: int = 200, overlap: int = 50, max_chunks: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_chunks = max_chunks
        self.stride = chunk_size - overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        
        if len(words) <= self.chunk_size:
            return [text]
        
        chunks = []
        for i in range(0, len(words), self.stride):
            chunk_words = words[i:i + self.chunk_size]
            if chunk_words:
                chunk = ' '.join(chunk_words)
                chunks.append(chunk)
            
            # if len(chunks) >= self.max_chunks:
            #     break
        
        return chunks