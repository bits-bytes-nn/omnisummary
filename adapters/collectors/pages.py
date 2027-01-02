"""What a collector does with links to other publishers' pages: drop the ones a reader cannot open, add the text."""

from __future__ import annotations

from urllib.parse import urlparse

from adapters.research_backends import access_controlled, extract_pages
from domain.aggregator import normalize_url
from domain.models import CollectedItem
from shared import PLATFORM_HOSTS, logger


async def refused_urls(items: list[CollectedItem]) -> set[str]:
    """The items' URLs that are paid, bot-checked or refused for an ordinary reader.

    Tavily reads a page from its own servers, so without this check such a page would reach the digest around its
    control. Platform pages (X, Reddit, YouTube) are not a publisher's control to respect or get around."""
    return await access_controlled(
        [it.url for it in items if urlparse(normalize_url(it.url)).netloc not in PLATFORM_HOSTS]
    )


async def add_page_text(items: list[CollectedItem], *, stage: str) -> None:
    """Append each page's text to what the source already gave (that stays first: a news page opens on menus and other
    stories' headlines, past character 1,500 on 81 of 100 mk and edaily pages, and the ranker reads the opening). A page
    that reads shorter or not at all leaves the item as it was. Only for items the
    access check let through."""
    pages = await extract_pages(list(dict.fromkeys(it.url for it in items)), stage=stage) if items else {}
    filled = added = 0
    for item in items:
        page = pages.get(item.url, "")
        if len(page) > len(item.text):
            item.text = f"{item.text.strip()}\n\n{page}" if item.text.strip() else page
            filled += 1
            added += len(page)
    logger.info("%s: added the page text to %d of %d items (+%d chars)", stage, filled, len(items), added)
