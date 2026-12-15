import scrapy
import trafilatura

from bs4 import BeautifulSoup
from urllib.parse import urlparse, urldefrag, urlunparse
from scraper.items import WebsiteItem


class ISROSpider(scrapy.Spider):

    name = "isro"

    allowed_domains = [
        "isro.gov.in",
    ]

    start_urls = [
        "https://www.isro.gov.in/",
    ]

    custom_settings = {
        "DEPTH_LIMIT": 3,
    }

    # File extensions that should not be crawled as HTML
    excluded_extensions = (
        ".pdf", ".jpg", ".jpeg", ".png",
        ".gif", ".svg", ".zip", ".doc",
        ".docx", ".xls", ".xlsx", ".ppt",
        ".pptx", ".mp4", ".mp3",
        ".webp", ".rar", ".7z"
    )

    def start_requests(self):

        for url in self.start_urls:
            yield self.create_request(url)

    # -----------------------------------------
    # URL NORMALIZATION
    # -----------------------------------------

    def normalize_url(self, url):

        url, _ = urldefrag(url)

        parsed = urlparse(url)

        # Remove unnecessary trailing slash except root
        path = parsed.path or "/"

        if path != "/":
            path = path.rstrip("/")

        # Remove query parameters only if you have
        # established they are not needed for the source.
        return urlunparse((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            parsed.query,
            ""
        ))

    # -----------------------------------------
    # DOMAIN VALIDATION
    # -----------------------------------------

    def is_allowed_domain(self, url):

        hostname = urlparse(url).hostname or ""

        return any(
            hostname == domain or
            hostname.endswith("." + domain)
            for domain in self.allowed_domains
        )

    # -----------------------------------------
    # REQUEST CREATION
    # -----------------------------------------

    def create_request(self, url):

        url = self.normalize_url(url)

        domain = urlparse(url).hostname or ""

        playwright_domains = self.crawler.settings.getlist(
            "PLAYWRIGHT_DOMAINS"
        )

        use_playwright = any(
            domain == d or domain.endswith("." + d)
            for d in playwright_domains
        )

        meta = {}

        if use_playwright:

            meta["playwright"] = True

            meta["playwright_include_page"] = False

        return scrapy.Request(
            url=url,
            callback=self.parse,
            errback=self.errback,
            meta=meta,
            dont_filter=False,
        )

    # -----------------------------------------
    # MAIN PAGE PARSER
    # -----------------------------------------

    def parse(self, response):

        content_type = response.headers.get(
            "Content-Type", b""
        ).decode(
            "utf-8",
            errors="ignore"
        ).lower()

        # Only process HTML pages
        if "text/html" not in content_type:
            return

        url = response.url

        html = response.text

        # -------------------------------------
        # 1. BEAUTIFUL SOUP EXTRACTION
        # -------------------------------------

        soup = BeautifulSoup(
            html,
            "lxml"
        )

        # Page title
        title_tag = soup.find("title")

        title = (
            title_tag.get_text(" ", strip=True)
            if title_tag else None
        )

        # Meta description
        description_tag = soup.find(
            "meta",
            attrs={"name": "description"}
        )

        description = (
            description_tag.get("content", "").strip()
            if description_tag else None
        )

        # Extract headings
        headings = []

        for tag in soup.find_all(
            ["h1", "h2", "h3", "h4"]
        ):

            heading_text = tag.get_text(
                " ",
                strip=True
            )

            if heading_text:

                headings.append({
                    "tag": tag.name,
                    "text": heading_text
                })

        # Extract tables
        tables = []

        for table in soup.find_all("table"):

            rows = []

            for tr in table.find_all("tr"):

                cells = [
                    cell.get_text(
                        " ",
                        strip=True
                    )
                    for cell in tr.find_all(
                        ["th", "td"]
                    )
                ]

                if cells:
                    rows.append(cells)

            if rows:
                tables.append(rows)

        # Extract canonical URL
        canonical_tag = soup.find(
            "link",
            rel="canonical"
        )

        canonical_url = None

        if canonical_tag and canonical_tag.get("href"):

            canonical_url = response.urljoin(
                canonical_tag["href"]
            )

        # Extract language
        language = None

        if soup.html:
            language = soup.html.get("lang")

        # -------------------------------------
        # 2. TRAFILATURA EXTRACTION
        # -------------------------------------

        markdown = trafilatura.extract(
            html,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_images=False,
            favor_precision=True,
        )

        markdown = markdown or ""

        # -------------------------------------
        # 3. DOCUMENT METADATA
        # -------------------------------------

        metadata = {
            "title": title,
            "description": description,
            "canonical_url": canonical_url,
            "source_url": url,
            "headings": headings,
            "tables": tables,
            "language": language,
            "scraper": "scrapy_trafilatura_beautifulsoup",
        }

        # Skip pages with no meaningful extracted content
        if not markdown.strip():

            self.logger.warning(
                f"No extractable content: {url}"
            )

        else:

            yield WebsiteItem(
                url=url,
                html=html,
                markdown=markdown,
                metadata=metadata,
            )

        # -------------------------------------
        # 4. INTERNAL LINK DISCOVERY
        # -------------------------------------

        for link in soup.find_all(
            "a",
            href=True
        ):

            href = link["href"].strip()

            if not href:
                continue

            if href.startswith((
                "mailto:",
                "tel:",
                "javascript:",
                "data:"
            )):
                continue

            next_url = response.urljoin(href)

            next_url = self.normalize_url(next_url)

            parsed = urlparse(next_url)

            # HTTP / HTTPS only
            if parsed.scheme not in (
                "http",
                "https"
            ):
                continue

            # Restrict crawling to approved domains
            if not self.is_allowed_domain(next_url):
                continue

            # Skip non-HTML file extensions
            if parsed.path.lower().endswith(
                self.excluded_extensions
            ):
                continue

            # Schedule next page
            yield self.create_request(next_url)

    # -----------------------------------------
    # REQUEST ERROR HANDLING
    # -----------------------------------------

    def errback(self, failure):

        request = failure.request

        self.logger.error(
            f"Request failed: {request.url} | "
            f"Error: {failure.value}"
        )
