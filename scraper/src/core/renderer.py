"""Browser renderer using Playwright with HTTP-first approach."""
import asyncio
import random
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import requests
from requests.exceptions import RequestException
from playwright.async_api import async_playwright, Page, Browser, TimeoutError as PWTimeoutError

from ..config import Config


@dataclass
class RenderResult:
    """Result of rendering a URL."""
    url: str
    html: Optional[str] = None
    success: bool = False
    error: Optional[str] = None


BLOCKED_INDICATORS = [
    "access denied", "403 forbidden", "404 not found", "page not found",
    "blocked", "captcha", "recaptcha", "hcaptcha", "robot", 
    "verify you are human", "please enable javascript",
    "checking your browser", "just a moment", "cloudflare", "ddos protection",
    "error 404", "error 403", "error 500", "error 502", "error 503",
    "site not available", "under maintenance", "cf-ray",
    "akamai", "perimeterx", "attention required", "bot detected",
    "access to this page has been denied"
]

JS_INDICATORS = [
    'noscript', 'javascript required', 'enable javascript',
    'react-root', 'ng-app', '__next', 'nuxt', '_nuxt',
    'id="app"', 'id="root"', 'data-reactroot'
]

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Cache-Control": "max-age=0",
}


class BrowserRenderer:
    """Handles HTTP-first rendering with Playwright fallback."""
    
    def __init__(self):
        self._browser: Optional[Browser] = None
        self._playwright = None
        self._session = requests.Session()
        self._session.headers.update(HTTP_HEADERS)
    
    async def start(self):
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=True)
    
    async def stop(self):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()
        self._session.close()
    
    def _is_blocked(self, html: str, url: str) -> Optional[str]:
        """Check if content is blocked, error page, or redirect."""
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script/style to get visible text
        for tag in soup(['script', 'style', 'noscript']):
            tag.decompose()
        
        title = soup.title.get_text(strip=True) if soup.title else ""
        body_text = soup.body.get_text(separator=' ', strip=True)[:2000] if soup.body else ""
        
        # Check title + visible text only
        text_to_check = f"{title} {body_text}".lower()
        
        # Only check for definitive block indicators
        strict_indicators = [
            "access denied", "403 forbidden", "404 not found", 
            "verify you are human", "please enable javascript",
            "checking your browser", "just a moment", "ddos protection",
            "error 403", "error 404", "error 500", "error 502", "error 503",
            "site not available", "under maintenance", "attention required",
            "access to this page has been denied"
        ]
        
        for indicator in strict_indicators:
            if indicator in text_to_check:
                return f"Blocked: {indicator} detected"
        
        # Check for redirect pages
        if '<meta http-equiv="refresh"' in html.lower():
            return "Redirect page detected"
        
        return None
    
    def _needs_js(self, html: str) -> bool:
        """Check if page needs JavaScript rendering."""
        html_lower = html.lower()
        
        # Very short content likely needs JS
        if len(html) < 1000:
            return True
        
        # Check for JS framework indicators
        for indicator in JS_INDICATORS:
            if indicator in html_lower:
                return True
        
        # Check if body has minimal content
        body_start = html_lower.find('<body')
        body_end = html_lower.find('</body>')
        if body_start != -1 and body_end != -1:
            body_content = html[body_start:body_end]
            # Remove tags and check text length
            import re
            text = re.sub(r'<[^>]+>', '', body_content)
            if len(text.strip()) < 200:
                return True
        
        return False
    
    def _validate_content(self, html: str, original_url: str) -> Optional[str]:
        """Validate that HTML is actual content, not error/redirect."""
        # Check blocked
        block_reason = self._is_blocked(html, original_url)
        if block_reason:
            return block_reason
        
        # Check minimum content
        if len(html) < Config.MIN_CONTENT_LENGTH:
            return "Empty or near-empty DOM"
        
        return None
    
    async def _try_http_request(self, url: str) -> Optional[RenderResult]:
        """Try simple HTTP request first."""
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._session.get(url, timeout=15, allow_redirects=True)
            )
            
            # Check for error status codes
            if response.status_code >= 400:
                return RenderResult(url=url, error=f"HTTP {response.status_code}")
            
            html = response.text
            
            # Check if URL changed significantly (redirect to different domain)
            original_domain = urlparse(url).netloc
            final_domain = urlparse(response.url).netloc
            if original_domain != final_domain:
                return None  # Fall back to Playwright
            
            # Validate content
            error = self._validate_content(html, url)
            if error:
                return None  # Fall back to Playwright
            
            # Check if needs JS rendering
            if self._needs_js(html):
                return None  # Fall back to Playwright
            
            return RenderResult(url=url, html=html, success=True)
            
        except RequestException:
            return None  # Fall back to Playwright
    
    async def _smart_wait(self, page: Page):
        """Wait until content stabilizes."""
        max_wait = 5000
        check_interval = 300
        elapsed = 0
        last_len = 0
        
        while elapsed < max_wait:
            content_len = await page.evaluate("""
                () => document.body ? document.body.innerText.length : 0
            """)
            
            if content_len > 200 and content_len == last_len:
                return
            
            last_len = content_len
            await page.wait_for_timeout(check_interval)
            elapsed += check_interval
    
    async def _render_with_playwright(self, url: str) -> RenderResult:
        """Render URL using Playwright."""
        context = await self._browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent=HTTP_HEADERS["User-Agent"],
            extra_http_headers={
                "Accept-Language": HTTP_HEADERS["Accept-Language"],
                "Accept": HTTP_HEADERS["Accept"],
            }
        )
        page = await context.new_page()
        
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=Config.TIMEOUT)
            await self._smart_wait(page)
            
            if Config.ENABLE_SCROLL:
                await self._scroll_page(page)
            
            html = await page.content()
            
            # Validate content
            error = self._validate_content(html, url)
            if error:
                return RenderResult(url=url, error=error)
            
            return RenderResult(url=url, html=html, success=True)
            
        finally:
            await context.close()
    
    async def _scroll_page(self, page: Page):
        """Scroll page to trigger lazy-loading."""
        await page.evaluate("""
            async () => {
                const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
                const height = document.body.scrollHeight;
                const step = window.innerHeight;
                
                for (let y = 0; y < height; y += step) {
                    window.scrollTo(0, y);
                    await delay(200);
                }
                window.scrollTo(0, 0);
            }
        """)
    
    async def render(self, url: str, retries: int = Config.MAX_RETRIES) -> RenderResult:
        """Render URL with HTTP-first approach, Playwright fallback."""
        
        # # Try HTTP first
        # http_result = await self._try_http_request(url)
        # if http_result:
        #     if http_result.success:
        #         return http_result
        #     # If HTTP returned definite error, don't retry with Playwright
        #     if http_result.error and "HTTP 4" in http_result.error:
        #         return http_result
        
        # Playwright fallback with retries
        last_error = None
        
        for attempt in range(retries):
            try:
                return await self._render_with_playwright(url)
                
            except PWTimeoutError:
                last_error = "Timeout"
            except Exception as e:
                last_error = str(e)
            
            if attempt < retries - 1:
                delay = min(2 ** attempt + random.uniform(0.5, 1.5), 10)
                await asyncio.sleep(delay)
        
        return RenderResult(url=url, error=last_error or "Unknown error")
