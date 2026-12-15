
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse


class LocalStoragePipeline:

    def __init__(self):
        self.base_dir = Path("data")

        self.raw_dir = self.base_dir / "raw" / "websites"
        self.markdown_dir = (
            self.base_dir / "extracted" / "markdown"
        )
        self.json_dir = (
            self.base_dir / "extracted" / "json"
        )
        self.metadata_dir = self.base_dir / "metadata"

        self.manifest_path = (
            self.metadata_dir / "documents.jsonl"
        )

        # Create directories
        for directory in [
            self.raw_dir,
            self.markdown_dir,
            self.json_dir,
            self.metadata_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def process_item(self, item, spider):

        url = item["url"]

        # Generate a unique document ID from URL
        url_hash = hashlib.sha256(
            url.encode("utf-8")
        ).hexdigest()

        document_id = f"isro_{url_hash[:16]}"

        domain = urlparse(url).netloc.replace(":", "_")

        # Domain-based storage
        raw_domain_dir = self.raw_dir / domain
        md_domain_dir = self.markdown_dir / domain
        json_domain_dir = self.json_dir / domain

        raw_domain_dir.mkdir(parents=True, exist_ok=True)
        md_domain_dir.mkdir(parents=True, exist_ok=True)
        json_domain_dir.mkdir(parents=True, exist_ok=True)

        # File paths
        html_path = raw_domain_dir / f"{document_id}.html"
        md_path = md_domain_dir / f"{document_id}.md"
        json_path = json_domain_dir / f"{document_id}.json"

        # Save original HTML
        html_content = item["html"]

        html_path.write_text(
            html_content,
            encoding="utf-8"
        )

        # Save extracted Markdown
        markdown = item.get("markdown") or ""

        md_path.write_text(
            markdown,
            encoding="utf-8"
        )

        # Construct metadata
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
            "scraped_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "success",
            "metadata": metadata,
        }

        # Save structured JSON
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(
                record,
                f,
                indent=4,
                ensure_ascii=False
            )

        # Append to master document manifest
        with self.manifest_path.open(
            "a",
            encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

        spider.logger.info(
            f"Stored document: {document_id}"
        )

        return item
