"""Firecrawl tools: live web research (PRD §6). Pages are truncated so tool output stays within budget."""

import asyncio
import json

from firecrawl import AsyncFirecrawl
from pydantic import BaseModel, Field, HttpUrl

from ..text import truncate
from .registry import AgentTool, ToolContext, ToolError, ToolResult

PAGE_CHARS = 6_000
TOTAL_CHARS = 24_000
CACHE_TTL_S = 600


class SearchParams(BaseModel):
    query: str = Field(min_length=2, description="Search query")
    limit: int = Field(5, ge=1, le=8, description="Number of results (1-8)")
    read_pages: bool = Field(True, description="Also fetch page content for each result")


class UrlParams(BaseModel):
    url: HttpUrl = Field(description="Absolute http(s) URL")


class UrlsParams(BaseModel):
    urls: list[HttpUrl] = Field(min_length=1, max_length=5)


class CrawlParams(BaseModel):
    url: HttpUrl
    limit: int = Field(5, ge=1, le=15)
    focus: str | None = Field(None, description="Natural-language hint for which pages matter")


class MapParams(BaseModel):
    url: HttpUrl = Field(description="The site's home page or a section of it")
    search: str | None = Field(None, description="What page you are looking for, e.g. \"refund policy\" or \"baggage allowance\"")
    limit: int = Field(20, ge=1, le=50)


class ExtractParams(BaseModel):
    url: HttpUrl
    instruction: str = Field(min_length=5, description="What to extract, including the fields you want")


def _url(doc) -> str | None:
    if getattr(doc, "url", None):
        return doc.url
    meta = getattr(doc, "metadata", None)
    return (meta and (meta.source_url or meta.url)) or None


def _title(doc) -> str:
    meta = getattr(doc, "metadata", None)
    return getattr(doc, "title", None) or (meta and meta.title) or "Untitled"


def _pages(docs: list, per_page: int = PAGE_CHARS) -> str:
    budget, blocks = TOTAL_CHARS, []
    for d in docs:
        if budget <= 0:
            break
        body = truncate(d.markdown or d.summary or "", min(per_page, budget))
        budget -= len(body)
        blocks.append(f"### {_title(d)}\nURL: {_url(d) or 'unknown'}\n\n{body}")
    return "\n\n---\n\n".join(blocks)


def _wrap(err: Exception) -> ToolError:
    status = getattr(err, "status_code", None) or getattr(err, "status", None)
    return ToolError(f"Firecrawl: {err}", transient=isinstance(status, int) and (status == 429 or status >= 500))


def create_firecrawl_tools(api_key: str, api_url: str | None = None, timeout_s: float = 45) -> list[AgentTool]:
    client = AsyncFirecrawl(api_key=api_key, **({"api_url": api_url} if api_url else {}))

    async def web_search(p: SearchParams, ctx: ToolContext) -> ToolResult:
        ctx.progress(f"Searching the web for “{p.query}”")
        kwargs = {"limit": p.limit, "sources": ["web"]}
        if p.read_pages:
            kwargs["scrape_options"] = {"formats": ["markdown"], "only_main_content": True}
        try:
            res = await client.search(p.query, **kwargs)
        except Exception as err:
            raise _wrap(err) from err
        results = res.web or []
        if not results:
            return ToolResult(content=f'No web results for "{p.query}".', data={"query": p.query, "results": []})
        per = TOTAL_CHARS // len(results)
        blocks = []
        for i, r in enumerate(results, 1):
            snippet = getattr(r, "description", None) or (getattr(r, "metadata", None) and r.metadata.description) or ""
            body = f"\n{truncate(r.markdown, per)}" if p.read_pages and getattr(r, "markdown", None) else ""
            blocks.append(f"[{i}] {_title(r)}\nURL: {_url(r)}\n{snippet}{body}")
        sources = [u for u in (_url(r) for r in results) if u]
        return ToolResult(content="\n\n---\n\n".join(blocks), sources=sources,
                          data={"query": p.query, "results": [{"url": _url(r), "title": _title(r)} for r in results]})

    async def scrape_url(p: UrlParams, ctx: ToolContext) -> ToolResult:
        url = str(p.url)
        ctx.progress(f"Scraping {url}")
        try:
            doc = await client.scrape(url, formats=["markdown"], only_main_content=True)
        except Exception as err:
            raise _wrap(err) from err
        return ToolResult(content=_pages([doc], PAGE_CHARS * 2), sources=[_url(doc) or url],
                          data={"url": url, "title": _title(doc), "chars": len(doc.markdown or "")})

    async def scrape_urls(p: UrlsParams, ctx: ToolContext) -> ToolResult:
        urls = [str(u) for u in p.urls]
        ctx.progress(f"Scraping {len(urls)} pages")
        settled = await asyncio.gather(*(client.scrape(u, formats=["markdown"], only_main_content=True) for u in urls), return_exceptions=True)
        docs = [d for d in settled if not isinstance(d, BaseException)]
        failures = [f"{u}: {d}" for u, d in zip(urls, settled) if isinstance(d, BaseException)]
        if not docs:
            raise ToolError("All scrapes failed: " + "; ".join(failures))
        content = _pages(docs, TOTAL_CHARS // len(docs)) + (f"\n\nFailed: {'; '.join(failures)}" if failures else "")
        return ToolResult(content=content, sources=[u for u in map(_url, docs) if u], data={"scraped": len(docs), "failures": failures})

    async def crawl_site(p: CrawlParams, ctx: ToolContext) -> ToolResult:
        url = str(p.url)
        ctx.progress(f"Crawling {url} (up to {p.limit} pages)")
        try:
            job = await client.crawl(url=url, limit=p.limit, prompt=p.focus, poll_interval=2,
                                     scrape_options={"formats": ["markdown"], "only_main_content": True})
        except Exception as err:
            raise _wrap(err) from err
        if job.status == "failed":
            raise ToolError(f"Crawl of {url} failed")
        docs = job.data or []
        return ToolResult(content=_pages(docs, TOTAL_CHARS // max(1, len(docs))), sources=[u for u in map(_url, docs) if u],
                          data={"url": url, "status": job.status, "pages": len(docs), "credits": job.credits_used})

    async def map_site(p: MapParams, ctx: ToolContext) -> ToolResult:
        url = str(p.url)
        ctx.progress(f"Listing pages on {url}" + (f" about “{p.search}”" if p.search else ""))
        try:
            res = await client.map(url, search=p.search, limit=p.limit)
        except Exception as err:
            raise _wrap(err) from err
        links = [(getattr(l, "url", None) or str(l), getattr(l, "title", None) or "") for l in (res.links or [])]
        if not links:
            return ToolResult(f"No pages found on {url}" + (f" for “{p.search}”." if p.search else "."), {"url": url, "links": []})
        lines = "\n".join(f"- {title or '(untitled)'}: {link}" for link, title in links)
        return ToolResult(f"Pages on {url}, most relevant first:\n{lines}\n\nScrape the right one with scrape_url.",
                          {"url": url, "search": p.search, "links": [link for link, _ in links]})

    async def extract_structured(p: ExtractParams, ctx: ToolContext) -> ToolResult:
        url = str(p.url)
        ctx.progress(f"Extracting structured data from {url}")
        try:
            doc = await client.scrape(url, formats=[{"type": "json", "prompt": p.instruction}])
        except Exception as err:
            raise _wrap(err) from err
        return ToolResult(content=truncate(json.dumps(doc.json, ensure_ascii=False, indent=2), TOTAL_CHARS),
                          sources=[_url(doc) or url], data={"url": url, "json": doc.json})

    return [
        AgentTool("web_search", "Search the live web for current information. Returns titles, URLs and snippets; with read_pages=true "
                  "also returns the main content of each result page. Use for general questions, news, facts and comparisons across the web. Not for "
                  "jobs on a specific site (searching or filtering on amazon.in, booking sites): use browser_task for those.",
                  "firecrawl", SearchParams, web_search, timeout_s=timeout_s, retries=2, cache_ttl_s=CACHE_TTL_S),
        AgentTool("scrape_url", "Fetch a single web page and return its main content as markdown. Use when you already know the URL.",
                  "firecrawl", UrlParams, scrape_url, timeout_s=timeout_s, retries=2, cache_ttl_s=CACHE_TTL_S),
        AgentTool("scrape_urls", "Fetch several known URLs in parallel (max 5) and return the main content of each.",
                  "firecrawl", UrlsParams, scrape_urls, timeout_s=timeout_s, retries=1, cache_ttl_s=CACHE_TTL_S),
        AgentTool("crawl_site", "Crawl a website starting at a URL and return content from up to `limit` pages. Slower and costlier than "
                  "scrape; use only when several pages of one site are needed.",
                  "firecrawl", CrawlParams, crawl_site, timeout_s=max(timeout_s, 120), cache_ttl_s=CACHE_TTL_S),
        AgentTool("map_site", "List the pages of a website, ranked by a search phrase. Use to find the exact page on a known site "
                  "(e.g. an airline's baggage rules) before scraping it, instead of crawling or guessing URLs. Fast and cheap.",
                  "firecrawl", MapParams, map_site, timeout_s=timeout_s, retries=1, cache_ttl_s=CACHE_TTL_S),
        AgentTool("extract_structured", 'Extract structured data from a page as JSON following an instruction, e.g. "list each hotel with '
                  'name, nightly price and rating".', "firecrawl", ExtractParams, extract_structured, timeout_s=timeout_s, retries=1,
                  cache_ttl_s=CACHE_TTL_S),
    ]
