import hashlib
import logging
import time
from email.utils import parsedate_to_datetime
from threading import Lock
from urllib.error import HTTPError
import uuid

from SPARQLWrapper import SPARQLWrapper, JSON
from src.cache.store import get_cache
from src.config import WIKIDATA_SPARQL_ENDPOINT, USER_AGENT

logger = logging.getLogger(__name__)

agent_id = uuid.uuid4()

sparql = SPARQLWrapper(WIKIDATA_SPARQL_ENDPOINT, agent=USER_AGENT)
# sparql = SPARQLWrapper(WIKIDATA_SPARQL_ENDPOINT, agent=f"aqa sparql agent: {agent_id}")

# ponytail: This limiter covers one process; use a shared limiter for multiple workers.
_query_lock = Lock()
_next_request_at = 0.0
_request_interval = 1.0


def execute_query(client: SPARQLWrapper, query: str, timeout: int = 60):
    """Run a SELECT query with pacing, bounded 429 retries and persistent caching.

    Successful bindings use the existing cache, which has no expiry.
    """
    global _next_request_at, _request_interval

    cache_key = "sparql:" + hashlib.sha256(
        f"{client.endpoint}\n{query.strip()}".encode("utf-8")
    ).hexdigest()
    with _query_lock:
        cache = get_cache()
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        client.setQuery(query)
        client.setReturnFormat(JSON)
        client.setTimeout(timeout)
        for attempt in range(4):
            delay = _next_request_at - time.monotonic()
            if delay > 0:
                logger.info("Waiting %.1fs before querying Wikidata", delay)
                time.sleep(delay)
            _next_request_at = time.monotonic() + _request_interval
            try:
                bindings = client.query().convert()["results"]["bindings"]
            except HTTPError as error:
                if error.code != 429:
                    raise

                # delay = 60 * (2 ** attempt)
                delay = 60 * (1 + attempt)
                retry_after = (error.headers or {}).get("Retry-After")
                if retry_after:
                    try:
                        delay = max(delay, int(retry_after))
                    except ValueError:
                        try:
                            delay = max(
                                delay,
                                parsedate_to_datetime(retry_after).timestamp() - time.time(),
                            )
                        except (TypeError, ValueError, OverflowError):
                            pass

                # Keep subsequent QIDs at 1 request/min after an outage rate limit.
                _request_interval = 60.0
                _next_request_at = time.monotonic() + delay
                if attempt == 3:
                    logger.warning("Wikidata still rate-limited after 3 retries; stopping")
                    raise
                logger.warning(
                    "Wikidata HTTP 429; waiting %.1fs before retry %d/3",
                    delay, attempt + 1,
                )
            else:
                cache.set(cache_key, bindings)
                return bindings
