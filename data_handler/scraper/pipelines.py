"""Save crawled website and PDF data with metadata in the local data tree."""

import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse


class LocalStoragePipeline:
    # The cap covers the entire data tree, including raw and extracted copies.
    MAX_DATA_BYTES = 4 * 1024 * 1024 * 1024
    MAX_DOCUMENT_BYTES = 100 * 1024 * 1024

    @classmethod
    def from_crawler(cls, crawler):
        pipeline = cls()
        pipeline.crawler = crawler
        return pipeline

    def __init__(self):
        self.base_dir = Path("data")
        self.raw_dir = self.base_dir / "raw" / "websites"
        self.markdown_dir = self.base_dir / "extracted" / "markdown"
        self.json_dir = self.base_dir / "extracted" / "json"
        self.pdf_dir = self.base_dir / "raw" / "pdfs"
        self.metadata_dir = self.base_dir / "metadata"
        self.manifest_path = self.metadata_dir / "documents.jsonl"

        for directory in [
            self.raw_dir, self.markdown_dir, self.json_dir,
            self.pdf_dir, self.metadata_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def tree_size(self):
        return sum(
            path.stat().st_size
            for path in self.base_dir.rglob("*")
            if path.is_file()
        )

    def ensure_capacity(self, additions, append_paths=()):
        additions = [(Path(path), len(content)) for path, content in additions]
        append_paths = {Path(path) for path in append_paths}
        current_size = self.tree_size()
        additional_size = sum(
            size if path in append_paths else max(
                0, size - (path.stat().st_size if path.exists() else 0)
            )
            for path, size in additions
        )
        if current_size + additional_size > self.MAX_DATA_BYTES:
            self.crawler.spider.logger.warning(
                "Storage cap reached; skipping item. Current=%s bytes, "
                "next item=%s bytes, cap=%s bytes",
                current_size, additional_size, self.MAX_DATA_BYTES,
            )
            return False
        if any(
            size > self.MAX_DOCUMENT_BYTES
            for path, size in additions
            if path != self.manifest_path
        ):
            self.crawler.spider.logger.warning("Skipping item larger than 100 MiB")
            return False
        return True

    def process_item(self, item):
        spider = self.crawler.spider
        if "body" in item:
            return self.process_pdf(item, spider)
        return self.process_website(item, spider)

    def process_website(self, item, spider):
        url = item["url"]
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
        document_id = f"isro_{url_hash[:16]}"
        domain = urlparse(url).netloc.replace(":", "_")

        raw_domain_dir = self.raw_dir / domain
        md_domain_dir = self.markdown_dir / domain
        json_domain_dir = self.json_dir / domain
        html_path = raw_domain_dir / f"{document_id}.html"
        md_path = md_domain_dir / f"{document_id}.md"
        json_path = json_domain_dir / f"{document_id}.json"
        html_content = item["html"]
        markdown = item.get("markdown") or ""
        metadata = item.get("metadata", {})
        record = {
            "document_id": document_id,
            "url": url,
            "domain": domain,
            "title": metadata.get("title"),
            "description": metadata.get("description"),
            "content_type": "text/html",
            "raw_file": str(html_path),
            "markdown_file": str(md_path),
            "json_file": str(json_path),
            "content_length": len(markdown),
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "status": "success",
            "metadata": metadata,
        }
        json_content = json.dumps(record, indent=4, ensure_ascii=False)
        manifest_content = json.dumps(record, ensure_ascii=False) + "\n"
        additions = [
            (html_path, html_content.encode("utf-8")),
            (md_path, markdown.encode("utf-8")),
            (json_path, json_content.encode("utf-8")),
            (self.manifest_path, manifest_content.encode("utf-8")),
        ]
        if not self.ensure_capacity(additions, append_paths=(self.manifest_path,)):
            return item

        for directory in [raw_domain_dir, md_domain_dir, json_domain_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_content, encoding="utf-8")
        md_path.write_text(markdown, encoding="utf-8")
        json_path.write_text(json_content, encoding="utf-8")
        self.write_manifest(record)
        spider.logger.info("Stored website: %s", document_id)
        return item

    def process_pdf(self, item, spider):
        url = item["url"]
        pdf_content = item["body"]
        pdf_hash = hashlib.sha256(pdf_content).hexdigest()
        document_id = f"isro_pdf_{pdf_hash[:16]}"
        domain = urlparse(url).netloc.replace(":", "_")
        pdf_domain_dir = self.pdf_dir / domain
        pdf_path = pdf_domain_dir / f"{document_id}.pdf"
        json_path = self.metadata_dir / f"{document_id}.json"

        if pdf_path.exists():
            spider.logger.info("Duplicate PDF content: %s", url)
            return item

        metadata = item.get("metadata", {})
        record = {
            "document_id": document_id,
            "url": url,
            "domain": domain,
            "title": metadata.get("title"),
            "content_type": "application/pdf",
            "raw_file": str(pdf_path),
            "json_file": str(json_path),
            "content_length": len(pdf_content),
            "sha256": pdf_hash,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "status": "downloaded",
            "metadata": metadata,
        }
        json_content = json.dumps(record, indent=4, ensure_ascii=False)
        manifest_content = json.dumps(record, ensure_ascii=False) + "\n"
        additions = [
            (pdf_path, pdf_content),
            (json_path, json_content.encode("utf-8")),
            (self.manifest_path, manifest_content.encode("utf-8")),
        ]
        if not self.ensure_capacity(additions, append_paths=(self.manifest_path,)):
            return item

        pdf_domain_dir.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(pdf_content)
        json_path.write_text(json_content, encoding="utf-8")
        self.write_manifest(record)
        spider.logger.info("Stored PDF: %s", document_id)
        return item

    def write_manifest(self, record):
        with self.manifest_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
