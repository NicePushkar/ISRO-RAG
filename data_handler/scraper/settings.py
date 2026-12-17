"""Configure crawl behavior, request limits, and Playwright browser handling."""

BOT_NAME = "isro_rag_scraper"

SPIDER_MODULES = ["scraper.spiders"]
NEWSPIDER_MODULE = "scraper.spiders"

# Respect website crawling policies
ROBOTSTXT_OBEY = True

# Crawling limits
CONCURRENT_REQUESTS = 8
DOWNLOAD_DELAY = 1.0
CONCURRENT_REQUESTS_PER_DOMAIN = 4

# Crawl depth
DEPTH_LIMIT = 3
DEPTH_PRIORITY = 1

# Automatic throttling
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 1
AUTOTHROTTLE_MAX_DELAY = 10

# Playwright integration
DOWNLOAD_HANDLERS = {
    "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
    "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
}

TWISTED_REACTOR = (
    "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
)

PLAYWRIGHT_BROWSER_TYPE = "chromium"
PLAYWRIGHT_LAUNCH_OPTIONS = {
    "headless": True,
}

# Browser concurrency
PLAYWRIGHT_MAX_CONTEXTS = 4
PLAYWRIGHT_MAX_PAGES_PER_CONTEXT = 4

# Enable our storage pipeline
ITEM_PIPELINES = {
    "scraper.pipelines.LocalStoragePipeline": 300,
}

# Request timeout
DOWNLOAD_TIMEOUT = 60

# Logging
LOG_LEVEL = "INFO"

# Prevent cookies from leaking between unrelated requests
COOKIES_ENABLED = False

# User agent
USER_AGENT = (
    "ISRO-RAG-ResearchBot/1.0 "
    "(academic research)"
)

# Do not use Playwright for every page.
# Add only domains that require JavaScript rendering.
PLAYWRIGHT_DOMAINS = [
    # "example.isro.gov.in",
]
