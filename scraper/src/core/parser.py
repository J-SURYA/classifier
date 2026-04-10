"""HTML parser and cleaner using BeautifulSoup."""
from bs4 import BeautifulSoup


class HTMLParser:
    """Parses and cleans HTML content."""
    
    REMOVE_TAGS = ["script", "style"]
    
    @staticmethod
    def parse(html: str) -> str:
        """Clean HTML by removing script/style and fixing structure."""
        soup = BeautifulSoup(html, "html.parser")
        
        # Remove unwanted tags
        for tag in HTMLParser.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()
        
        # Return prettified, valid HTML
        return soup.prettify()
