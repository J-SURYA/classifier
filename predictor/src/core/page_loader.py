"""Page loader — cache-or-pipeline logic for prediction-time page acquisition."""

import asyncio
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..config import Config
from ..utils.logger import Logger

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scraper.src.core.renderer import BrowserRenderer
from scraper.src.core.parser import HTMLParser
from extractor.src.core.document_extractor import DocumentExtractor


@dataclass
class PageData:
    url: str
    url_id: str
    folder: Path
    text: str
    data_json: dict
    raw_html_path: str
    parsed_html_path: str
    data_json_path: str
    data_txt_path: str
    extraction_timestamp: str
    cache_hit: bool
    scrape_seconds: float
    extract_seconds: float


class PageLoader:
    """For a given URL, return PageData — from cache or by running the pipeline."""

    _REQUIRED_FILES = ("raw.html", "parsed.html", "data.json", "data.txt")

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT)
        self._html_parser = HTMLParser()

    async def load(self, url: str, folder: Path) -> PageData:
        """Return PageData for *url*, scraping/extracting only when necessary."""
        url_id = folder.name

        if self._cache_hit(folder):
            Logger.debug(f"Cache hit: {url_id}")
            return self._read_artifacts(
                url,
                url_id,
                folder,
                cache_hit=True,
                scrape_seconds=0.0,
                extract_seconds=0.0,
            )

        Logger.info(f"Cache miss for {url_id} — running pipeline")
        scrape_start = time.perf_counter()
        await self._run_scrape(url, folder)
        scrape_seconds = time.perf_counter() - scrape_start

        extract_start = time.perf_counter()
        await asyncio.get_event_loop().run_in_executor(
            self._executor, self._run_extract, url, url_id, folder
        )
        extract_seconds = time.perf_counter() - extract_start

        return self._read_artifacts(
            url,
            url_id,
            folder,
            cache_hit=False,
            scrape_seconds=scrape_seconds,
            extract_seconds=extract_seconds,
        )

    def _cache_hit(self, folder: Path) -> bool:
        """True only if every required file exists and is non-empty."""
        for fname in self._REQUIRED_FILES:
            fpath = folder / fname
            try:
                if not fpath.exists() or fpath.stat().st_size == 0:
                    return False
            except OSError:
                return False
        return True

    async def _run_scrape(self, url: str, folder: Path) -> None:
        """Render URL with Playwright and write raw.html + parsed.html."""
        folder.mkdir(parents=True, exist_ok=True)
        renderer = BrowserRenderer()
        await renderer.start()
        try:
            result = await renderer.render(url, retries=Config.MAX_RETRIES)
            if not result.success or not result.html:
                raise RuntimeError(result.error or "Renderer returned no HTML")

            parsed_html = self._html_parser.parse(result.html)

            await asyncio.get_event_loop().run_in_executor(
                self._executor,
                self._write_files,
                folder,
                result.html,
                parsed_html,
            )
        finally:
            await renderer.stop()

    def _run_extract(self, url: str, url_id: str, folder: Path) -> None:
        """Extract parsed.html → data.json + data.txt."""
        parsed_html = (folder / "parsed.html").read_text(encoding="utf-8")
        extractor = DocumentExtractor(parsed_html, url, url_id)
        data = extractor.extract()

        (folder / "data.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (folder / "data.txt").write_text(data["full_text"], encoding="utf-8")

    def _read_artifacts(
        self,
        url: str,
        url_id: str,
        folder: Path,
        *,
        cache_hit: bool,
        scrape_seconds: float,
        extract_seconds: float,
    ) -> PageData:
        text = (folder / "data.txt").read_text(encoding="utf-8").strip()
        data_json = json.loads((folder / "data.json").read_text(encoding="utf-8"))

        # Prefer timestamp from metadata if available, else now
        ts = (
            data_json.get("metadata", {}).get("extraction_timestamp")
            or datetime.now(timezone.utc).isoformat()
        )

        return PageData(
            url=url,
            url_id=url_id,
            folder=folder,
            text=text,
            data_json=data_json,
            raw_html_path=str(folder / "raw.html"),
            parsed_html_path=str(folder / "parsed.html"),
            data_json_path=str(folder / "data.json"),
            data_txt_path=str(folder / "data.txt"),
            extraction_timestamp=ts,
            cache_hit=cache_hit,
            scrape_seconds=float(scrape_seconds),
            extract_seconds=float(extract_seconds),
        )

    @staticmethod
    def _write_files(folder: Path, raw_html: str, parsed_html: str) -> None:
        (folder / "raw.html").write_text(raw_html, encoding="utf-8")
        (folder / "parsed.html").write_text(parsed_html, encoding="utf-8")
