import scrapy


class WebsiteItem(scrapy.Item):
    url = scrapy.Field()
    html = scrapy.Field()
    markdown = scrapy.Field()
    metadata = scrapy.Field()
