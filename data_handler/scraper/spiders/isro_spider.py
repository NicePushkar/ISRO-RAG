"""Crawl selected space-sector websites and extract pages and PDF documents."""

import scrapy
import trafilatura

from bs4 import BeautifulSoup
from urllib.parse import urlparse, urldefrag, urlunparse
from data_handler.scraper.items import WebsiteItem, PDFItem


class ISROSpider(scrapy.Spider):
    name = "isro"

    allowed_domains = ["isro.gov.in", "inspace.gov.in", "dos.gov.in", "pib.gov.in"]

    # Curated high-value institutional sources. Reports and PDFs are discovered
    # from these indexes; the API tables in isro_data remain a separate data source.
    start_urls = [
        "https://www.isro.gov.in/media_isro/pdf/IndianSpacePolicy2023.pdf",
        "https://www.isro.gov.in/IndiaSpacePolicy.html",
        "https://www.inspace.gov.in/policies",
        "https://www.inspace.gov.in/guidelines",
        "https://www.inspace.gov.in/inspace_hin?id=inspace_publications",
        "https://www.dos.gov.in/policies",
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=1947442&lang=1&reg=3",
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2248424&lang=1&reg=3",
        "https://www.isro.gov.in/AnnualReports.html",
        "https://www.isro.gov.in/publications.html",
        "https://www.isro.gov.in/LaunchMissions.html",
        "https://www.isro.gov.in/SpacecraftMissions.html",
        "https://www.isro.gov.in/ISRO_EN/RLVTD_Launchers.html",
        "https://www.isro.gov.in/isro_centre.html",
        "https://www.inspace.gov.in/inspace?id=inspace_about_inspace",
    ]

    custom_settings = {
        "DEPTH_LIMIT": 2,
        "DOWNLOAD_MAXSIZE": 100 * 1024 * 1024,
    }

    excluded_extensions = (
        ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".doc",
        ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".mp4", ".mp3",
        ".webp", ".rar", ".7z", ".css", ".js",
    )

    def start_requests(self):
        for url in self.start_urls:
            yield self.create_request(url)

    def normalize_url(self, url):
        url, _ = urldefrag(url)
        parsed = urlparse(url)
        path = parsed.path or "/"
        if path != "/":
            path = path.rstrip("/")
        return urlunparse((
            parsed.scheme.lower(), parsed.netloc.lower(), path, "",
            parsed.query, "",
        ))

    def is_allowed_domain(self, url):
        hostname = urlparse(url).hostname or ""
        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in self.allowed_domains
        )

    def create_request(self, url):
        url = self.normalize_url(url)
        hostname = urlparse(url).hostname or ""
        meta = {"playwright": True} if hostname.endswith("inspace.gov.in") else {}
        return scrapy.Request(
            url=url,
            callback=self.parse,
            errback=self.errback,
            meta=meta,
            dont_filter=False,
        )

    def parse(self, response):
        content_type = response.headers.get(
            "Content-Type", b""
        ).decode("utf-8", errors="ignore").lower()
        is_pdf = (
            "application/pdf" in content_type
            or urlparse(response.url).path.lower().endswith(".pdf")
        )
        if is_pdf:
            yield PDFItem(
                url=response.url,
                body=response.body,
                metadata={"source_type": "pdf", "content_type": content_type},
            )
            return
        if "text/html" not in content_type:
            return

        html = response.text
        soup = BeautifulSoup(html, "lxml")
        title_tag = soup.find("title")
        title = title_tag.get_text(" ", strip=True) if title_tag else None
        description_tag = soup.find("meta", attrs={"name": "description"})
        description = (
            description_tag.get("content", "").strip()
            if description_tag else None
        )
        headings = [
            {"tag": tag.name, "text": tag.get_text(" ", strip=True)}
            for tag in soup.find_all(["h1", "h2", "h3", "h4"])
            if tag.get_text(" ", strip=True)
        ]
        tables = []
        for table in soup.find_all("table"):
            rows = []
            for tr in table.find_all("tr"):
                cells = [
                    cell.get_text(" ", strip=True)
                    for cell in tr.find_all(["th", "td"])
                ]
                if cells:
                    rows.append(cells)
            if rows:
                tables.append(rows)

        canonical_tag = soup.find("link", rel="canonical")
        canonical_url = (
            response.urljoin(canonical_tag["href"])
            if canonical_tag and canonical_tag.get("href") else None
        )
        metadata = {
            "title": title,
            "description": description,
            "canonical_url": canonical_url,
            "source_url": response.url,
            "headings": headings,
            "tables": tables,
            "language": soup.html.get("lang") if soup.html else None,
            "scraper": "scrapy_trafilatura_beautifulsoup",
        }
        markdown = trafilatura.extract(
            html,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_images=False,
            favor_precision=True,
        ) or ""
        if markdown.strip():
            yield WebsiteItem(
                url=response.url,
                html=html,
                markdown=markdown,
                metadata=metadata,
            )
        else:
            self.logger.warning("No extractable content: %s", response.url)

        for link in soup.find_all("a", href=True):
            href = link["href"].strip()
            if not href or href.startswith(("mailto:", "tel:", "javascript:", "data:")):
                continue
            next_url = self.normalize_url(response.urljoin(href))
            parsed = urlparse(next_url)
            if parsed.scheme not in ("http", "https"):
                continue
            if not self.is_allowed_domain(next_url):
                continue
            if "session_timeout.do" in parsed.path.lower():
                continue
            if parsed.path.lower().endswith(self.excluded_extensions):
                continue
            yield self.create_request(next_url)

    def errback(self, failure):
        request = failure.request
        self.logger.error("Request failed: %s | Error: %s", request.url, failure.value)
