# main.py
import threading
import asyncio
import logging
from flask import Flask
from dotenv import load_dotenv

from scraper.services.json_loader import load_targets_from_json
from scraper.services.scraper_service import run_scraper
from scraper.controllers.scrape_controller import scrape_api_bp

load_dotenv()

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# Flask app
flask_app = Flask(__name__)
flask_app.register_blueprint(scrape_api_bp, url_prefix="/api/v1/scrape")


def start_scraper_background():
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        logging.info("🔄 Starting scraper in background thread...")
        loop.run_until_complete(run_scraper())
    except Exception as e:
        logging.exception("❌ Scraper thread crashed")


if __name__ == "__main__":

    # Load targets from urls.json
    urls = load_targets_from_json()
    print(urls)
    if not urls:
        logging.error("❌ urls.json not found or empty")
    else:
        for u in urls:
            logging.info(f"✅ Loaded URL: {u.get('domain')}")

    # Start scraper thread
    logging.info("🚀 Launching scraper thread...")
    t = threading.Thread(target=start_scraper_background, daemon=True)
    t.start()

    # Give scraper time to start
    import time
    time.sleep(2)

  

    # Start Flask server
    logging.info("🌐 Starting Flask server on http://0.0.0.0:5000")
    import werkzeug.serving
    werkzeug.serving.run_simple("0.0.0.0", 5000, flask_app, threaded=True)
