"""Define the Scrapy item fields for website pages and downloaded PDFs."""

import scrapy


class WebsiteItem(scrapy.Item):
    url = scrapy.Field()
    html = scrapy.Field()
    markdown = scrapy.Field()
    metadata = scrapy.Field()


class PDFItem(scrapy.Item):
    url = scrapy.Field()
    body = scrapy.Field()
    metadata = scrapy.Field()
