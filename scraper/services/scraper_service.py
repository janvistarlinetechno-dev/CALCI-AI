# scraper/services/scraper_service.py
import asyncio
import logging

from scraper.services.json_loader import load_targets_from_json
from scraper.utils.scraping_playwright import scrape_combined
from scraper.utils.globel import init_browser, set_scraper_context, set_stop_event

browser = None
stop_event = None
scraper_task = None
is_running = False


async def run_scraper():
    global browser, stop_event, scraper_task, is_running

    if is_running:
        logging.info("⚠ Scraper already running")
        return

    logging.info("🚀 Starting JSON-only scraper")
    is_running = True

    targets = load_targets_from_json()
    if not targets:
        logging.warning("⚠ No targets found in urls.json")
        is_running = False
        return

    stop_event = asyncio.Event()
    set_stop_event(stop_event)

    try:
        browser = await init_browser()
        context = await browser.new_context()
        set_scraper_context(context)

        async def send_func(payload):
            logging.info(f"📤 SCRAPED DATA:\n{payload}")

        scraper_task = asyncio.create_task(
            scrape_combined(
                context=context,
                targets=targets,
                stop_event=stop_event,
                send_func=send_func,
            )
        )

        logging.info(f"✅ Scraper running with {len(targets)} targets")
        await scraper_task

    except Exception:
        logging.exception("❌ Scraper crashed")

    finally:
        is_running = False
        set_scraper_context(None)
        if browser:
            await browser.close()
        logging.info("🧹 Scraper stopped cleanly")


def stop_scraper():
    global stop_event, scraper_task
    logging.info("🛑 Stop requested")

    if stop_event:
        stop_event.set()

    if scraper_task and not scraper_task.done():
        scraper_task.cancel()
