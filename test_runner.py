import asyncio
import logging
from playwright.async_api import async_playwright

from scraper.utils.scraping_playwright import scrape_combined


# ---------------- LOG SETUP ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# ---------------- DUMMY SEND FUNC ----------------
def dummy_send(payload):
    print("\n📨 SEND_FUNC PAYLOAD ↓")
    print(payload)


# ---------------- DUMMY TARGETS ----------------
DUMMY_TARGETS = [
    # -------- HTML TARGET --------
    {
        "_id": "html_1",
        "name": "Example HTML Test",
        "domain": "https://example.com",
        "target": "h1",
        "mode": "css",
        "scrap_from": "HTML"
    },

    # -------- API TARGET --------
    {
        "_id": "api_1",
        "name": "Dummy API Test",
        "domain": "https://jsonplaceholder.typicode.com/todos/1",
        "scrap_from": "API"
    }
]


# ---------------- MAIN RUNNER ----------------
async def main():
    stop_event = asyncio.Event()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()

        print("\n🚀 STARTING SCRAPER TEST\n")

        # Start scraper
        scraper_task = asyncio.create_task(
            scrape_combined(
                context=context,
                targets=DUMMY_TARGETS,
                stop_event=stop_event,
                send_func=dummy_send
            )
        )

        # Keep process alive for 30 seconds
        try:
            for i in range(30):
                await asyncio.sleep(1)
        finally:
            print("\n🛑 STOPPING SCRAPER\n")
            stop_event.set()
            await asyncio.sleep(2)
            scraper_task.cancel()

        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
