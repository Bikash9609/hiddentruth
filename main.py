from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import urlparse

import pandas as pd
from ddgs import DDGS
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn

from location_ml import (
    append_remote_india_training_example,
    get_remote_india_training_stats,
    is_remote_india_location,
)

DEFAULT_PRIMARY_SKILLS = "React, Node.js, Express.js, JavaScript, TypeScript"
DEFAULT_TRANSITION_SKILLS = "Python, AI, LLM, NLP, LangChain, RAG"
KNOWN_SKILLS = [
    "react",
    "node",
    "node.js",
    "express",
    "javascript",
    "typescript",
    "python",
    "ai",
    "llm",
    "nlp",
    "langchain",
    "rag",
    "machine learning",
    "django",
    "flask",
]
AGGREGATOR_HOST_PATTERNS = [
    "hnhiring",
    "dailyremote",
    "remoteok",
    "remoteyeah",
    "itjobswatch",
    "internshala",
    "freelancer.",
    "turing.com/jobs",
    "arc.dev/remote-jobs",
    "indeed.",
    "linkedin.com/jobs",
]
TRUSTED_JOB_HOST_PATTERNS = [
    "greenhouse.io",
    "lever.co",
    "workdayjobs.com",
    "ashbyhq.com",
    "smartrecruiters.com",
    "myworkdayjobs.com",
    "job-boards.greenhouse.io",
]
JOB_PATH_HINTS = [
    "/jobs/",
    "/job/",
    "/careers/",
    "/career/",
    "/positions/",
    "/openings/",
    "/apply/",
]
AGGREGATOR_PROTO = (
    "top companies hiring now, best remote jobs, job board, browse jobs, categories, "
    "search jobs, latest jobs, work from home jobs, job vacancies, all remote jobs"
)
JOB_POST_PROTO = (
    "responsibilities requirements qualifications benefits salary apply now full time "
    "experience years role team about the role what you will do"
)
AGGREGATOR_TERMS = [
    "all jobs",
    "latest jobs",
    "top companies",
    "job board",
    "job search",
    "job vacancies",
    "browse jobs",
    "find jobs",
    "remote jobs hiring now",
]
JOB_TERMS = [
    "responsibilities",
    "requirements",
    "qualifications",
    "benefits",
    "apply now",
    "full-time",
    "full time",
    "about the role",
    "what you'll do",
    "minimum qualifications",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("jobs-dashboard")
TRACKING_FILE = Path("job_tracking_state.json")


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self.lock:
            now = time.monotonic()
            if now < self.next_allowed:
                time.sleep(self.next_allowed - now)
            self.next_allowed = time.monotonic() + self.interval


def parse_salary_to_lpa(text: str) -> float | None:
    if not text:
        return None

    lower = text.lower().replace(",", " ")
    values = [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)", lower)]
    if not values:
        return None

    if "lpa" in lower or "lac" in lower or "lakh" in lower:
        return max(values)
    if "inr" in lower:
        inr_values = [v / 100000 for v in values if v >= 100000]
        return max(inr_values) if inr_values else None
    if "usd" in lower or "$" in lower:
        usd_values = [v for v in values if v >= 1000]
        if usd_values:
            yearly_usd = max(usd_values)
            yearly_inr = yearly_usd * 83
            return yearly_inr / 100000
    return None


def days_old(value: str) -> int | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return (datetime.now(UTC) - dt).days
    except ValueError:
        return None


def load_tracking_state() -> dict[str, list[dict[str, Any]]]:
    if not TRACKING_FILE.exists():
        return {"done": [], "discarded": []}
    try:
        raw = json.loads(TRACKING_FILE.read_text(encoding="utf-8"))
        done = raw.get("done", []) if isinstance(raw, dict) else []
        discarded = raw.get("discarded", []) if isinstance(raw, dict) else []
        return {
            "done": done if isinstance(done, list) else [],
            "discarded": discarded if isinstance(discarded, list) else [],
        }
    except Exception as exc:
        logger.warning("tracking load failed | err=%s", exc)
        return {"done": [], "discarded": []}


def save_tracking_state(state: dict[str, list[dict[str, Any]]]) -> None:
    TRACKING_FILE.write_text(json.dumps(state, ensure_ascii=True, indent=2), encoding="utf-8")


def fetch_jobs(
    keyword: str,
    category: str,
    limit: int,
    on_job: Callable[[dict[str, Any], int, int], None] | None = None,
    discarded_urls: set[str] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    logger.info(
        "fetch_jobs start | keyword=%s category=%s limit=%s", keyword, category, limit
    )
    del category
    blocked_urls = discarded_urls or set()
    search_query = f'{keyword.strip()} remote job OR "work from home"'
    limiter = RateLimiter(requests_per_second=1.5)
    now = datetime.now(UTC)
    fetch_timeout_sec = 5 * 60
    started_at = time.monotonic()
    ollama_model = "qwen2.5:0.5b"
    ollama_lock = threading.Lock()

    def timed_out() -> bool:
        return (time.monotonic() - started_at) >= fetch_timeout_sec

    def parse_relative_post_date(text: str) -> str:
        lower = text.lower()
        match = re.search(r"(\d+)\s+(hour|day|week|month|year)s?\s+ago", lower)
        if not match:
            return ""
        value = int(match.group(1))
        unit = match.group(2)
        if unit == "hour":
            dt = now - timedelta(hours=value)
        elif unit == "day":
            dt = now - timedelta(days=value)
        elif unit == "week":
            dt = now - timedelta(weeks=value)
        elif unit == "month":
            dt = now - timedelta(days=value * 30)
        else:
            dt = now - timedelta(days=value * 365)
        return dt.isoformat()

    def detect_skills(text: str) -> list[str]:
        lower = text.lower()
        return sorted({skill for skill in KNOWN_SKILLS if skill in lower})

    def extract_company(hostname: str, title: str) -> str:
        words = re.split(r"[-|@]", title)
        if len(words) > 1 and words[-1].strip():
            return words[-1].strip()
        if hostname:
            return hostname.replace("www.", "").split(".")[0].title()
        return "Unknown"

    def is_aggregator_url(href: str, title: str) -> bool:
        text = f"{href} {title}".lower()
        return any(pattern in text for pattern in AGGREGATOR_HOST_PATTERNS)

    def is_probable_job_url(href: str) -> bool:
        text = href.lower()
        if any(pattern in text for pattern in TRUSTED_JOB_HOST_PATTERNS):
            return True
        if any(hint in text for hint in JOB_PATH_HINTS):
            return True
        return bool(re.search(r"/[a-z0-9-]{8,}$", text))

    def passes_link_prefilter(href: str, title: str) -> bool:
        text = f"{href} {title}".lower()
        if not href.startswith(("http://", "https://")):
            return False
        blocked_patterns = [
            "/search?",
            "/jobs/search",
            "/jobs?",
            "/category/",
            "/categories/",
            "/tag/",
            "/tags/",
            "/feed",
            "/blog",
            "/news",
        ]
        if any(p in text for p in blocked_patterns) and not is_probable_job_url(href):
            return False
        if is_aggregator_url(href, title) and not is_probable_job_url(href):
            return False
        return True

    def extract_links_from_markdown(markdown: str) -> list[str]:
        links = re.findall(r"\[[^\]]+\]\((https?://[^)\s]+)\)", markdown)
        cleaned = []
        for link in links:
            cut = link.split("#")[0].strip()
            if cut:
                cleaned.append(cut)
        return cleaned

    def is_same_domain_or_known_ats(base_host: str, link: str) -> bool:
        host = urlparse(link).netloc.lower()
        if not host:
            return False
        if host == base_host:
            return True
        full = f"https://{host}"
        return any(pattern in full for pattern in TRUSTED_JOB_HOST_PATTERNS)

    def classify_page_mlish(text: str) -> tuple[bool, float]:
        if not text.strip():
            return True, 1.0
        snippet = text[:12000]
        link_count = len(re.findall(r"\[[^\]]+\]\((https?://[^)\s]+)\)", snippet))
        agg_term_hits = sum(1 for t in AGGREGATOR_TERMS if t in snippet.lower())
        job_term_hits = sum(1 for t in JOB_TERMS if t in snippet.lower())
        vec = TfidfVectorizer(stop_words="english", max_features=2000)
        mat = vec.fit_transform([AGGREGATOR_PROTO, JOB_POST_PROTO, snippet])
        agg_score = float(cosine_similarity(mat[2:3], mat[0:1])[0][0])
        job_score = float(cosine_similarity(mat[2:3], mat[1:2])[0][0])

        # Small ML classifier trained on synthetic archetypes + runtime features.
        train_features = [
            [0.85, 0.10, 80, 7, 0],   # strong aggregator
            [0.80, 0.15, 45, 6, 1],   # aggregator w/ some role mentions
            [0.70, 0.25, 30, 4, 1],   # mixed listing
            [0.15, 0.80, 5, 0, 8],    # clean job post
            [0.20, 0.75, 12, 1, 7],   # job post with related links
            [0.35, 0.60, 18, 2, 5],   # borderline job page
        ]
        train_labels = [1, 1, 1, 0, 0, 0]  # 1=aggregator, 0=job page
        clf = LogisticRegression(random_state=42)
        clf.fit(train_features, train_labels)

        feat = [[agg_score, job_score, float(link_count), float(agg_term_hits), float(job_term_hits)]]
        agg_prob = float(clf.predict_proba(feat)[0][1])
        is_agg = agg_prob >= 0.5
        confidence = abs(agg_prob - 0.5) * 2
        return is_agg, confidence

    def normalize_llm_flags(parsed: dict[str, Any], fallback_text: str) -> dict[str, bool]:
        flags = {
            "aggregator": bool(parsed.get("aggregator", False)),
            "proper_jd": bool(parsed.get("proper_jd", False)),
            "junk": bool(parsed.get("junk", False)),
        }
        true_keys = [k for k, v in flags.items() if v]
        if len(true_keys) == 1:
            return flags
        if len(true_keys) > 1:
            keep = true_keys[0]
            return {k: k == keep for k in flags}

        is_agg, _ = classify_page_mlish(fallback_text)
        if is_agg:
            return {"aggregator": True, "proper_jd": False, "junk": False}
        if len(fallback_text.strip()) < 140:
            return {"aggregator": False, "proper_jd": False, "junk": True}
        return {"aggregator": False, "proper_jd": True, "junk": False}

    def classify_page_ollama(text: str, page_url: str) -> dict[str, bool]:
        snippet = text[:1200]
        payload = {
            "model": ollama_model,
            "stream": False,
            "prompt": (
                "Classify web page into exactly one class.\n"
                "Use this basis:\n"
                "- If page is a single job detail with responsibilities/requirements/apply for one role -> proper_jd=true.\n"
                "- If page lists many jobs or is an index/search/category page -> aggregator=true.\n"
                "- If page is irrelevant/spam/empty/not a usable job page -> junk=true.\n"
                "Return JSON only: {\"aggregator\":bool,\"proper_jd\":bool,\"junk\":bool}.\n"
                "Key meaning: aggregator=list page, proper_jd=single job post, junk=irrelevant/unusable.\n"
                "Exactly one must be true.\n"
                f"URL: {page_url}\n"
                f"TEXT:\n{snippet}\n"
            ),
        }
        try:
            with ollama_lock:
                req = urlrequest.Request(
                    "http://localhost:11434/api/generate",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req, timeout=9) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
            outer = json.loads(raw)
            response_text = outer.get("response", "") if isinstance(outer, dict) else ""
            match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
            candidate = match.group(0) if match else response_text
            parsed = json.loads(candidate)
            if not isinstance(parsed, dict):
                raise ValueError("llm response is not object")
            return normalize_llm_flags(parsed, text)
        except (urlerror.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("ollama classify fallback | url=%s err=%s", page_url, exc)
            return normalize_llm_flags({}, text)

    def get_page_markdown(url: str) -> str:
        logger.info("extract start | url=%s", url)
        limiter.wait()
        try:
            try:
                extracted = DDGS(backend="duckduckgo").extract(url, fmt="text_markdown")
            except TypeError as exc:
                if "unexpected keyword argument 'backend'" not in str(exc):
                    raise
                extracted = DDGS().extract(url, fmt="text_markdown")
            content = extracted.get("content") if isinstance(extracted, dict) else ""
            text = content if isinstance(content, str) else ""
            logger.info("extract ok | url=%s chars=%s", url, len(text))
            return text
        except Exception as exc:
            logger.warning("extract fail | url=%s err=%s", url, exc)
            return ""

    def find_actual_job_page(
        seed_url: str, seed_title: str, seed_body: str
    ) -> tuple[str, str]:
        base_host = urlparse(seed_url).netloc.lower()
        visited: set[str] = set()
        queue: list[tuple[str, int, str]] = [
            (seed_url, 0, f"{seed_title}\n{seed_body}")
        ]
        best_url = seed_url
        best_text = seed_body
        best_job_score = -1.0

        while queue and not timed_out():
            current_url, depth, carried_text = queue.pop(0)
            if current_url in visited or depth > 3:
                continue
            visited.add(current_url)
            logger.info(
                "crawl visit | seed=%s depth=%s url=%s queue=%s visited=%s",
                seed_url,
                depth,
                current_url,
                len(queue),
                len(visited),
            )

            page_markdown = get_page_markdown(current_url)
            combined_text = f"{carried_text}\n{page_markdown}".strip()
            if not combined_text:
                logger.info("crawl skip empty | url=%s", current_url)
                continue

            llm_flags = classify_page_ollama(combined_text, current_url)
            vec = TfidfVectorizer(stop_words="english", max_features=1200)
            scores = vec.fit_transform([JOB_POST_PROTO, combined_text[:12000]])
            job_score = float(cosine_similarity(scores[1:2], scores[0:1])[0][0])

            if job_score > best_job_score:
                best_job_score = job_score
                best_url = current_url
                best_text = combined_text

            if llm_flags["proper_jd"] or (
                is_probable_job_url(current_url) and job_score > 0.06 and not llm_flags["aggregator"]
            ):
                logger.info(
                    "crawl hit job page | url=%s depth=%s job_score=%.4f flags=%s",
                    current_url,
                    depth,
                    job_score,
                    llm_flags,
                )
                return current_url, combined_text

            if llm_flags["junk"]:
                logger.info("crawl skip junk | url=%s", current_url)
                continue

            if depth >= 3:
                logger.info("crawl max depth reached | url=%s", current_url)
                continue

            for link in extract_links_from_markdown(page_markdown):
                if link in visited:
                    continue
                if not is_same_domain_or_known_ats(base_host, link):
                    continue
                queue.append((link, depth + 1, combined_text[:3000]))
            logger.info("crawl enqueue done | url=%s queue=%s", current_url, len(queue))

        logger.info("crawl fallback best | seed=%s best=%s", seed_url, best_url)
        return best_url, best_text

    def scrape_result(result: dict[str, Any]) -> dict[str, Any] | None:
        href = result.get("href") or result.get("url")
        if not href:
            logger.info("result skip no href")
            return None
        if href in blocked_urls:
            logger.info("result skip discarded seed | url=%s", href)
            return None
        title = (result.get("title") or "").strip()
        body = (result.get("body") or result.get("snippet") or "").strip()
        logger.info("result start | url=%s title=%s", href, title[:120])
        resolved_url, resolved_text = find_actual_job_page(href, title, body)
        if resolved_url in blocked_urls:
            logger.info("result skip discarded resolved | url=%s", resolved_url)
            return None
        parsed = urlparse(resolved_url)
        hostname = parsed.netloc.lower()

        combined = " ".join([title, body, resolved_text])
        llm_flags = classify_page_ollama(combined, resolved_url)
        if llm_flags["junk"]:
            logger.info("result skip llm junk | url=%s", resolved_url)
            return None
        if llm_flags["aggregator"] and not is_probable_job_url(resolved_url):
            logger.info("result skip llm aggregator | url=%s", resolved_url)
            return None
        if not llm_flags["proper_jd"]:
            logger.info("result skip non-proper-jd | url=%s flags=%s", resolved_url, llm_flags)
            return None
        salary_match = re.search(
            r"((?:inr|usd|\$|rs\.?)\s*[\d,]+(?:\.\d+)?(?:\s*-\s*(?:inr|usd|\$|rs\.?)?\s*[\d,]+(?:\.\d+)?)?(?:\s*(?:lpa|lakh|lac|per year|/year))?)",
            combined,
            flags=re.IGNORECASE,
        )
        salary = salary_match.group(1).strip() if salary_match else ""
        date_posted = parse_relative_post_date(f"{body} {resolved_text[:1200]}")
        tags = detect_skills(combined)
        is_remote = "remote" in combined.lower() or "work from home" in combined.lower()
        if not is_remote:
            logger.info("result skip not remote | url=%s", resolved_url)
            return None

        logger.info(
            "result accepted | url=%s company=%s tags=%s salary=%s",
            resolved_url,
            extract_company(hostname, title),
            len(tags),
            salary or "N/A",
        )
        return {
            "aggregator": llm_flags["aggregator"],
            "proper_jd": llm_flags["proper_jd"],
            "junk": llm_flags["junk"],
            "title": title or "Untitled role",
            "company_name": extract_company(hostname, title),
            "candidate_required_location": "Remote",
            "url": resolved_url,
            "publication_date": date_posted,
            "description": f"{body}\n\n{resolved_text[:6000]}".strip(),
            "tags": tags,
            "salary": salary,
        }

    limiter.wait()
    logger.info("ddgs search start | query=%s", search_query)
    query_variants = [
        search_query,
        f"{keyword.strip()} remote software engineer apply now",
        f"{keyword.strip()} careers remote",
        f"{keyword.strip()} greenhouse lever workday remote",
    ]
    backends = ["auto", "duckduckgo", "bing", "brave", "yahoo"]
    all_results: list[dict[str, Any]] = []
    seen_search_urls: set[str] = set()

    round_id = 0
    page = 1
    while len(all_results) < max(limit * 2, 80) and round_id < 25 and not timed_out():
        q = query_variants[round_id % len(query_variants)]
        backend = backends[round_id % len(backends)]
        target_batch = min(50, max(20, limit // 2))
        try:
            limiter.wait()
            try:
                batch = DDGS(backend=backend).text(
                    query=q,
                    region="in-en",
                    safesearch="moderate",
                    timelimit="m",
                    max_results=target_batch,
                    page=page,
                )
            except TypeError as exc:
                if "unexpected keyword argument 'backend'" not in str(exc):
                    raise
                batch = DDGS().text(
                    query=q,
                    region="in-en",
                    safesearch="moderate",
                    timelimit="m",
                    max_results=target_batch,
                    page=page,
                )
            logger.info(
                "ddgs batch done | round=%s page=%s backend=%s query=%s batch=%s",
                round_id + 1,
                page,
                backend,
                q[:90],
                len(batch),
            )
        except Exception as exc:
            logger.warning("ddgs batch fail | round=%s err=%s", round_id + 1, exc)
            batch = []

        if not batch:
            round_id += 1
            page = 1
            continue

        for item in batch:
            if timed_out():
                break
            href = item.get("href") or item.get("url")
            title = (item.get("title") or "").strip()
            if not href or href in seen_search_urls:
                continue
            if href in blocked_urls:
                continue
            if not passes_link_prefilter(href, title):
                continue
            seen_search_urls.add(href)
            all_results.append(item)

        round_id += 1
        page = page + 1 if (round_id % len(query_variants) == 0) else page

    search_results = all_results
    logger.info("ddgs search done | dedup_results=%s rounds=%s", len(search_results), round_id)

    jobs: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(scrape_result, r) for r in search_results]
        for future in as_completed(futures):
            if timed_out():
                logger.info("fetch timeout hit during scrape phase")
                break
            try:
                item = future.result()
            except Exception as exc:
                logger.warning("worker fail | err=%s", exc)
                continue
            if item and item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                jobs.append(item)
                if on_job:
                    try:
                        on_job(item, len(jobs), limit)
                    except Exception as exc:
                        logger.warning("on_job callback fail | err=%s", exc)
            logger.info("progress | accepted=%s unique_urls=%s", len(jobs), len(seen_urls))
            if len(jobs) >= limit:
                logger.info("target reached | accepted=%s limit=%s", len(jobs), limit)
                break
    timeout_hit = timed_out() and len(jobs) < limit
    logger.info("fetch_jobs done | accepted_jobs=%s timeout=%s", len(jobs), timeout_hit)
    return jobs[:limit], timeout_hit


def score_jobs(
    jobs: list[dict[str, Any]],
    primary_skills: list[str],
    transition_skills: list[str],
) -> pd.DataFrame:
    logger.info(
        "score_jobs start | jobs=%s primary_skills=%s transition_skills=%s",
        len(jobs),
        len(primary_skills),
        len(transition_skills),
    )
    if not jobs:
        logger.info("score_jobs no jobs")
        return pd.DataFrame()

    profile = " ".join(primary_skills + transition_skills)
    rows: list[dict[str, Any]] = []

    for job in jobs:
        title = job.get("title", "")
        company = job.get("company_name", "")
        location = job.get("candidate_required_location", "")
        url = job.get("url", "")
        date_posted = job.get("publication_date", "")
        description = job.get("description", "")
        tags = job.get("tags", []) or []
        salary_raw = job.get("salary", "")

        salary_lpa = parse_salary_to_lpa(salary_raw)
        posted_days = days_old(date_posted)
        blob = " ".join(
            [
                title,
                company,
                location,
                " ".join(tags),
                description,
            ]
        )
        rows.append(
            {
                "title": title,
                "company": company,
                "location": location,
                "salary_raw": salary_raw or "Not specified",
                "salary_lpa": salary_lpa,
                "posted_days": posted_days,
                "url": url,
                "tags": ", ".join(tags) if tags else "N/A",
                "text_blob": blob,
                "date_posted": date_posted,
            }
        )

    df = pd.DataFrame(rows)
    corpus = [profile] + df["text_blob"].fillna("").tolist()
    tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
    matrix = tfidf.fit_transform(corpus)
    ml_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    df["ml_match_score"] = (ml_scores * 100).round(2)

    lower_primary = [s.lower() for s in primary_skills]
    lower_transition = [s.lower() for s in transition_skills]

    def overlap_score(text: str) -> float:
        text_l = text.lower()
        primary_hits = sum(1 for s in lower_primary if s in text_l)
        transition_hits = sum(1 for s in lower_transition if s in text_l)
        return primary_hits * 6 + transition_hits * 8

    df["skill_overlap_score"] = df["text_blob"].map(overlap_score)
    freshness_bonus = df["posted_days"].apply(
        lambda d: max(0, 14 - d) if isinstance(d, int) and d >= 0 else 0
    )
    df["final_score"] = (
        df["ml_match_score"] + df["skill_overlap_score"] + freshness_bonus
    ).round(2)
    logger.info("score_jobs done | rows=%s", len(df))
    return df


web_app = FastAPI(title="Remote Jobs Dashboard")
WEB_DIR = Path(__file__).parent / "web"
INDEX_FILE = WEB_DIR / "index.html"


@web_app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    if not INDEX_FILE.exists():
        return HTMLResponse("<h3>index.html missing in ./web</h3>", status_code=500)
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@web_app.get("/api/tracking", response_class=JSONResponse)
def get_tracking() -> JSONResponse:
    return JSONResponse(load_tracking_state())


@web_app.post("/api/track", response_class=JSONResponse)
def update_tracking(payload: dict[str, Any]) -> JSONResponse:
    action = str(payload.get("action", "")).strip().lower()
    job = payload.get("job")
    if action not in {"done", "discarded"} or not isinstance(job, dict):
        return JSONResponse({"ok": False, "error": "Invalid payload"}, status_code=400)

    tracking = load_tracking_state()
    target = tracking[action]
    target_urls = {str(item.get("url", "")).strip() for item in target}
    url = str(job.get("url", "")).strip()
    if not url:
        return JSONResponse({"ok": False, "error": "Missing job url"}, status_code=400)
    if url not in target_urls:
        target.append(
            {
                "title": str(job.get("title", "")),
                "company": str(job.get("company", "")),
                "location": str(job.get("location", "")),
                "salary_raw": str(job.get("salary_raw", "")),
                "url": url,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        )
        save_tracking_state(tracking)
    return JSONResponse({"ok": True, "tracking": tracking})


@web_app.post("/api/fetch", response_class=JSONResponse)
def fetch_and_rank(payload: dict[str, Any]) -> JSONResponse:
    keyword = str(payload.get("keyword", "React Node Express Python AI LLM"))
    category = str(payload.get("category", "software-dev"))
    max_days_old = int(payload.get("max_days_old", 14))
    min_salary_lpa = int(payload.get("min_salary_lpa", 30))
    primary_skills = str(payload.get("primary_skills", DEFAULT_PRIMARY_SKILLS))
    transition_skills = str(payload.get("transition_skills", DEFAULT_TRANSITION_SKILLS))
    limit = int(payload.get("limit", 400))
    top_n = int(payload.get("top_n", 100))

    tracking = load_tracking_state()
    discarded_urls = {
        str(job.get("url", "")).strip() for job in tracking["discarded"] if job.get("url")
    }
    try:
        jobs, timeout_hit = fetch_jobs(
            keyword=keyword,
            category=category,
            limit=limit,
            discarded_urls=discarded_urls,
        )
    except Exception as exc:
        logger.exception("fetch failed")
        return JSONResponse(
            {"ok": False, "error": f"Failed to fetch jobs: {exc}"},
            status_code=500,
        )

    if not jobs:
        return JSONResponse({"ok": True, "timeout_hit": timeout_hit, "jobs": [], "tracking": tracking})

    pskills = [s.strip() for s in primary_skills.split(",") if s.strip()]
    tskills = [s.strip() for s in transition_skills.split(",") if s.strip()]
    df = score_jobs(jobs, pskills, tskills)
    if df.empty:
        return JSONResponse({"ok": True, "timeout_hit": timeout_hit, "jobs": [], "tracking": tracking})

    recency_cutoff = timedelta(days=max_days_old)
    now = datetime.now(UTC)
    df["date_dt"] = pd.to_datetime(df["date_posted"], errors="coerce", utc=True)
    df = df[
        (df["date_dt"].isna() | ((now - df["date_dt"]) <= recency_cutoff))
        & (df["salary_lpa"].isna() | (df["salary_lpa"] >= min_salary_lpa))
    ].copy()
    if df.empty:
        return JSONResponse({"ok": True, "timeout_hit": timeout_hit, "jobs": [], "tracking": tracking})

    df = df.sort_values(by="final_score", ascending=False)
    view = df.head(max(1, top_n)).copy()
    view["posted_days"] = view["posted_days"].apply(lambda d: f"{d}d" if isinstance(d, int) else "N/A")
    view["salary_lpa"] = view["salary_lpa"].apply(lambda s: f"{s:.1f} LPA" if isinstance(s, float) else "N/A")

    jobs_out: list[dict[str, Any]] = []
    for _, row in view.iterrows():
        jobs_out.append(
            {
                "title": row.get("title", ""),
                "company": row.get("company", ""),
                "location": row.get("location", ""),
                "salary_raw": row.get("salary_raw", ""),
                "salary_lpa": row.get("salary_lpa", "N/A"),
                "posted_days": row.get("posted_days", "N/A"),
                "final_score": float(row.get("final_score", 0.0)),
                "tags": row.get("tags", "N/A"),
                "url": row.get("url", ""),
            }
        )

    return JSONResponse(
        {
            "ok": True,
            "timeout_hit": timeout_hit,
            "jobs": jobs_out,
            "tracking": tracking,
        }
    )


if __name__ == "__main__":
    uvicorn.run(web_app, host="0.0.0.0", port=8000)
