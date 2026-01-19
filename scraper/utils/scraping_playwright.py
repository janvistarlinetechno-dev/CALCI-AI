
# utils/sraping_playwright.py
import asyncio
import logging
import hashlib
import inspect
import httpx
from typing import Tuple, Callable, Any, List
import json
from pathlib import Path

from scraper.training_data.regex_patterns import decode_inner_text
from scraper.utils.globel import get_scraper_context # for global current_context


html_pages: List[Tuple[dict, Any, asyncio.Task]] = []


# ========= GLOBAL IN-MEMORY CACHE =========

URL_STATE = {
    # url_id: {
    #   "hash": "...",
    #   "data": {...},
    #   "last_sent_ts": float
    # }
}

MIN_INTERVAL_SEC = 0.5  # 500ms rule
JSON_OUTPUT_PATH = "scraped_output.json"

# -----------------------
# Helper: hashing
# -----------------------
def _hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()



json_lock = asyncio.Lock()

async def save_to_json(payload):
    async with json_lock:
        file = Path(JSON_OUTPUT_PATH)

        if file.exists():
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except json.JSONDecodeError:
                logging.error("❌ JSON corrupted. Resetting file.")
                data = []
        else:
            data = []

        data.append(payload)

        with open(file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

def safe_send(send_func, payload):
    """
    Safely call send_func whether it's sync or async
    """
    try:
        if inspect.iscoroutinefunction(send_func):
            asyncio.create_task(send_func(payload))
        else:
            send_func(payload)
    except Exception:
        logging.exception("❌ send_func failed")


# -----------------------
# Watcher: watch a single page for a target_cfg and call send_func(payload)
# -----------------------

async def start_watch_for_cfg(
    target_cfg: dict,
    page,
    stop_event: asyncio.Event,
    send_func: Callable[[dict], Any]
):
    """
    Watch a single Playwright page for changes and send updates using send_func.
    SAFE for SPA / auto-refresh pages.
    """

    selector = target_cfg.get("target")
    mode = target_cfg.get("mode", "css")
    name = target_cfg.get("name", "Unnamed")

    if not selector:
        logging.warning(f"No selector defined for target '{name}'. Skipping watcher.")
        return

    # Build selector
    query = (
        f"#{selector.strip()}" if mode == "id"
        else f".{selector.strip()}" if mode == "class"
        else selector.strip()
    )

    def format_custom_json(cfg, records, inner_text):
        nm = cfg.get("name", "Unnamed")
        return {
            nm: {
                "domain": cfg.get("domain"),
                "url_id": str(cfg.get("_id", "")),
                "type": cfg.get("scrap_from", "HTML"),
                "inner_text": inner_text,
                "records": records,
                "target": cfg.get("target"),
                "mode": cfg.get("mode"),
                "only_on_change": cfg.get("only_on_change"),
                "interval_ms": cfg.get("interval_ms"),
                "created_at": cfg.get("created_at"),
                "updated_at": cfg.get("updated_at"),
            }
        }

    logging.info(f"▶ Watcher started for {name} | selector={query}")

    safe_send(send_func, {
        "type": "scraper_status",
        "url_id": str(target_cfg.get("_id")),
        "name": name,
        "status": "connected"
    })

    url_id = str(target_cfg.get("_id"))

    # ✅ WAIT FOR PAGE TO STABILIZE ONCE
    try:
        await page.wait_for_load_state("domcontentloaded")
        await page.wait_for_selector(query, timeout=20000)
    except Exception as e:
        logging.error(f"Initial selector wait failed for {name}: {e}")
        return

    locator = page.locator(query)

    while not stop_event.is_set():
        try:
            if page.is_closed():
                logging.warning(f"Page closed for {name}, stopping watcher")
                break

            # SPA / navigation safe
           

            # Element exists?
            if await locator.count() == 0:
                await asyncio.sleep(0.5)
                continue

            try:
                inner_text = await asyncio.wait_for(
                    locator.inner_text(),
                    timeout=5.0
                )
            except asyncio.TimeoutError:
                await asyncio.sleep(0.5)
                continue

            combined = inner_text or ""
            new_hash = _hash_text(combined)
            now = asyncio.get_event_loop().time()

            state = URL_STATE.get(url_id)

            # FIRST LOAD → store hash only
            if state is None:
                URL_STATE[url_id] = {
                    "hash": new_hash,
                    "data": None,
                    "last_sent_ts": 0
                }
                await asyncio.sleep(0.2)
                continue

            # NO CHANGE
            if state["hash"] == new_hash:
                await asyncio.sleep(0.2)
                continue

            # RATE LIMIT
            if (now - state["last_sent_ts"]) < MIN_INTERVAL_SEC:
                await asyncio.sleep(0.1)
                continue

            records = decode_inner_text(inner_text)
            entry = format_custom_json(target_cfg, records, inner_text)

            payload = {
                "type": "combined_scrape",
                "html_scrape": [entry],
                "api_scrape": []
            }

            URL_STATE[url_id].update({
                "hash": new_hash,
                "data": payload,
                "last_sent_ts": now
            })

            await save_to_json(payload)
            safe_send(send_func, payload)

        except asyncio.CancelledError:
            logging.info(f"Watcher cancelled for {name}")
            break

        except Exception as e:
            # 🔄 Navigation / SPA reload protection
            if "Execution context was destroyed" in str(e):
                logging.warning(f"🔄 Page navigated for {name}, retrying...")
                await asyncio.sleep(1)
                continue

            if "closed" in str(e).lower():
                logging.info(f"Page closed detected for {name}")
                break

            logging.exception(f"⚠ Watch loop error in {name}: {e}")
            await asyncio.sleep(0.5)

        await asyncio.sleep(0.1)


# -----------------------
# Open page helper (safe)
# -----------------------
async def open_page(context, url: str, timeout: int = 30000):
    """
    Open a page in the provided browser context and navigate to url.
    Returns page or raises.
    """
    page = await context.new_page()
    await page.goto(url, wait_until="domcontentloaded", timeout=timeout)

    return page
# -----------------------
# Open page and start watcher (returns page and the watcher task)
# -----------------------
async def open_page_and_start_watch(
    context,
    target_cfg: dict,
    stop_event: asyncio.Event,
    send_func: Callable[[dict], Any]
):
    """
    Opens a page for target_cfg and starts a watcher task
    ONLY after page becomes stable.
    Returns (page, task).
    """

    url = target_cfg.get("domain")
    selector = target_cfg.get("target")
    mode = target_cfg.get("mode", "css")

    # Build selector (same logic as watcher)
    query = (
        f"#{selector.strip()}" if mode == "id"
        else f".{selector.strip()}" if mode == "class"
        else selector.strip()
    )

    try:
        page = await context.new_page()

        # ✅ 1. Navigate safely
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)

        # ✅ 2. Wait until network is mostly idle (SPA safe)
        await page.wait_for_load_state("domcontentloaded")


        # ✅ 3. Wait once for selector (important!)
        if selector:
            await page.wait_for_selector(query, timeout=20000)

        # ✅ 4. Small buffer for JS-driven pages
        await asyncio.sleep(1)

    except Exception as e:
        try:
            safe_send(send_func, {
                "type": "scraper_status",
                "url_id": str(target_cfg.get("_id")),
                "url": url,
                "status": "error",
                "message": f"Failed to open page: {e}"
            })
        except Exception:
            logging.exception("send_func failed while reporting open_page error")

        # Cleanup
        try:
            if page and not page.is_closed():
                await page.close()
        except Exception:
            pass

        return None, None

    # ✅ 5. Start watcher ONLY after page is stable
    task = asyncio.create_task(
        start_watch_for_cfg(target_cfg, page, stop_event, send_func)
    )

    return page, task


# ----------------------------------------------------------------------
# ADD / UPDATE / DELETE handlers for dynamic live reload
# ----------------------------------------------------------------------
# utils/sraping_playwright.py

async def add_new_target(context, target_cfg: dict, stop_event: asyncio.Event, send_func: Callable[[dict], Any]):
    """
    Live add a new target into running scraper without restarting.
    Creates a new page, starts watcher, and appends to html_pages.
    """
    global html_pages
    
    logging.info(f"🔍 add_new_target called for: {target_cfg.get('domain')}")
    logging.info(f"🔍 Context valid: {context is not None}")
    logging.info(f"🔍 Stop event set: {stop_event.is_set()}")
    
    if context is None:
        context = get_scraper_context()

    page, task = await open_page_and_start_watch(context, target_cfg, stop_event, send_func)
    
    if not page:
        logging.error(f"❌ Failed to open new page for {target_cfg.get('domain')}")
        return
    
    html_pages.append((target_cfg, page, task))
    logging.info(f"✅ Successfully added NEW target live: {target_cfg.get('domain')}")
    logging.info(f"📊 Total pages now: {len(html_pages)}")

async def update_existing_target(context, updated_cfg: dict, stop_event: asyncio.Event, send_func):
    """
    Update existing target live:
      - close old page & task
      - open new page & start watcher
      - keep same index in html_pages
    """
    global html_pages

    if context is None:
        context = get_scraper_context()

    for i, (cfg, page, task) in enumerate(list(html_pages)):
        if str(cfg.get("_id")) == str(updated_cfg.get("_id")):
            try:
                if task:
                    task.cancel()
                    try:
                        await task
                    except:
                        pass
                if page and not page.is_closed():
                    await page.close()
            except Exception:
                pass

            new_page, new_task = await open_page_and_start_watch(
                context, updated_cfg, stop_event, send_func
            )

            if not new_page:
                logging.error("Failed to open updated page")
                return

            html_pages[i] = (updated_cfg, new_page, new_task)
            logging.info(f"🟡 Updated target live: {updated_cfg.get('domain')}")
            return

    logging.warning(f"No live target found to update for ID: {updated_cfg.get('_id')}")

async def delete_existing_target(url_id: str, notify_clients=None):
    global html_pages
    found = False
    for i, (cfg, page, task) in enumerate(list(html_pages)):
        if str(cfg.get("_id")) == str(url_id):
            found = True
            # Cancel watcher
            if task:
                task.cancel()
                try:
                    await task
                except:
                    pass

            # Close page safely
            try:
                if page and not page.is_closed():   # ✅ correct check
                    await page.close()
            except Exception as e:
                logging.warning(f"Page close error: {e}")

            # Remove from list
            html_pages = [entry for entry in html_pages if str(entry[0].get("_id")) != str(url_id)]
            logging.info(f"🔴 Deleted target live: {url_id}")

            # Notify clients
            if notify_clients:
                try:
                    await notify_clients({"action": "delete", "url_id": url_id})
                except Exception:
                    logging.exception("notify_clients failed after delete")
            break

    if not found:
        logging.warning(f"No live target found to delete for ID: {url_id}")
async def api_scraper(api_targets, stop_event, send_func):
    logging.info(f"🌐 API scraper started ({len(api_targets)} targets)")

    async with httpx.AsyncClient(timeout=10) as client:
        while not stop_event.is_set():
            for target in api_targets:
                url = target.get("domain")
                try:
                    resp = await client.get(url)
                    logging.info(f"🌐 API HIT {url} → {resp.status_code}")

                    if resp.status_code == 200:
                        payload = {
                            "type": "combined_scrape",
                            "html_scrape": [],
                            "api_scrape": [{
                                "url_id": str(target.get("_id")),
                                "domain": url,
                                "data": resp.text
                            }]
                        }

                        await save_to_json(payload)
                        safe_send(send_func, payload)

                except Exception as e:
                    logging.error(f"❌ API failed {url}: {e}")

            await asyncio.sleep(3)
# -----------------------
# Main combined scraper
# -----------------------
async def scrape_combined(context, targets, stop_event, send_func):
    html_targets = [t for t in targets if t.get("scrap_from") != "API"]
    api_targets = [t for t in targets if t.get("scrap_from") == "API"]

    logging.info(f"HTML targets: {len(html_targets)} | API targets: {len(api_targets)}")

    # HTML
    open_tasks = [
        open_page_and_start_watch(context, cfg, stop_event, send_func)
        for cfg in html_targets
    ]

    global html_pages
    results = await asyncio.gather(*open_tasks)
    html_pages = [(cfg, p, t) for cfg, (p, t) in zip(html_targets, results) if p]

    # API runs in background
    if api_targets:
        asyncio.create_task(api_scraper(api_targets, stop_event, send_func))

    try:
        while not stop_event.is_set():
            await asyncio.sleep(1)
    finally:
        logging.info("🧹 scrape_combined stopping")

