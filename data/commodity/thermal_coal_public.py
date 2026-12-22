"""Collect publicly readable Qinhuangdao Q5500 daily quotes; never bypass access checks."""
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import sleep
import json
import re

from bs4 import BeautifulSoup
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from data.historical.storage import write_parquet


LIST_URL = "https://coal.mysteel.com/market/pa307aaaaaaaa{page}.html"
ARTICLE = re.compile(r"https://coal\.mysteel\.com/m/\d{8}/[A-Za-z0-9]+\.html")
QUOTE = re.compile(
    r"价格总结[:：]\s*(?P<day>20\d{2}-\d{2}-\d{2}).{0,180}?"
    r"Q[＜<]5500.{0,130}?山西.{0,80}?价格\s*(?P<price>\d+(?:\.\d+)?)元/吨"
    r".{0,45}?Q5500", re.S,
)


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ResearchDataset/1.0)"})
    retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _html(session: requests.Session, url: str) -> tuple[str, bytes]:
    response = session.get(url, timeout=25)
    response.raise_for_status()
    raw = response.content
    html = raw.decode("utf-8", errors="replace")
    if "安全验证" in html or "captcha" in html.lower():
        raise PermissionError("Public page requires security verification")
    return html, raw


def _links(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    return list(dict.fromkeys(a["href"] for a in soup.find_all("a", href=True)
                              if "秦皇岛港动力煤价格行情" in a.get_text(" ", strip=True)
                              and ARTICLE.fullmatch(a["href"])))


def _quote(html: str) -> tuple[date, float] | None:
    text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
    match = QUOTE.search(text)
    if not match:
        return None
    return date.fromisoformat(match["day"]), float(match["price"])


def crawl_public_quotes(root: Path, start: str, end: str, max_pages: int = 5,
                        delay: float = 1.0) -> dict:
    """Save raw public pages and candidate observations; never promote sparse data to prices/."""
    raw_dir = root / "raw" / "mysteel_public"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = _session()
    if max_pages < 1:
        raise ValueError("max_pages must be positive")
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    rows, issues, seen, listed_days = [], [], set(), []
    stopped = "max_pages"
    for page in range(1, max_pages + 1):
        url = LIST_URL.format(page=page)
        try:
            html, raw = _html(session, url)
        except (requests.RequestException, PermissionError) as exc:
            issues.append({"url": url, "reason": f"{type(exc).__name__}: {exc}"})
            stopped = "access_or_network_error"
            break
        (raw_dir / f"list_{page}.html").write_bytes(raw)
        links = _links(html)
        if not links:
            stopped = "no_public_links"
            break
        for link in links:
            if link in seen:
                continue
            seen.add(link)
            stamp = re.search(r"/m/(\d{2})(\d{2})(\d{2})(\d{2})/", link)
            link_day = date(2000 + int(stamp.group(1)), int(stamp.group(2)), int(stamp.group(3)))
            listed_days.append(link_day)
            if not first <= link_day <= last:
                continue
            try:
                article, content = _html(session, link)
                parsed = _quote(article)
                if parsed is None:
                    issues.append({"url": link, "reason": "exact Q5500 quote unavailable or unrecognized"})
                else:
                    day, price = parsed
                    if first <= day <= last:
                        (raw_dir / (sha256(link.encode()).hexdigest()[:20] + ".html")).write_bytes(content)
                        rows.append({"trade_date": day, "raw_price": price, "source_url": link,
                                     "article_hour": int(re.search(r"/m/\d{6}(\d{2})/", link).group(1)),
                                     "source_sha256": sha256(content).hexdigest()})
            except (requests.RequestException, PermissionError) as exc:
                issues.append({"url": link, "reason": f"{type(exc).__name__}: {exc}"})
            sleep(delay)
        sleep(delay)
    frame = pd.DataFrame(rows, columns=["trade_date", "raw_price", "source_url", "article_hour", "source_sha256"])
    if not frame.empty:
        frame = frame.sort_values(["trade_date", "article_hour"]).drop_duplicates("trade_date", keep="last")
    write_parquet(frame, root / "thermal_coal_public_observations.parquet")
    result = {"status": "candidate_only", "records": len(frame), "pages_checked": page,
              "stopped": stopped, "first": str(frame.trade_date.min()) if len(frame) else None,
              "last": str(frame.trade_date.max()) if len(frame) else None,
              "oldest_listed": str(min(listed_days)) if listed_days else None,
              "newest_listed": str(max(listed_days)) if listed_days else None,
              "issues": issues}
    (root / "thermal_coal_public_status.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return {key: value for key, value in result.items() if key != "issues"} | {"issue_count": len(issues)}
