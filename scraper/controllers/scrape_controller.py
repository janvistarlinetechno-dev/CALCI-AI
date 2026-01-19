from flask import Blueprint, jsonify
from datetime import datetime
import asyncio
import logging
import numpy as np
from playwright.async_api import async_playwright

from scraper.services.json_loader import load_targets_from_json

scrape_api_bp = Blueprint("scrape_api", __name__)
logging.basicConfig(level=logging.INFO)


@scrape_api_bp.route("/scrape", methods=["POST"])

def api_scrape():
    """
    One-time scrape using targets from urls.json ONLY
    """

    targets = load_targets_from_json()
    if not targets:
        return jsonify({"detail": "No targets found in urls.json"}), 400

    async def scrape_pages():
        results = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                for target_cfg in targets:
                    url = target_cfg.get("domain") or target_cfg.get("url")
                    if not url:
                        continue

                    # 🔹 API scraping
                    if target_cfg.get("scrap_from") == "API":
                        import httpx
                        try:
                            async with httpx.AsyncClient(timeout=15) as client:
                                r = await client.get(url)
                                results.append({
                                    "status": "success",
                                    "name": target_cfg.get("name"),
                                    "type": "API",
                                    "data": r.json()
                                })
                        except Exception as e:
                            results.append({
                                "status": "error",
                                "url": url,
                                "message": str(e)
                            })
                        continue

                    # 🔹 HTML scraping
                    try:
                        page = await browser.new_page()
                        await page.goto(url, timeout=60000, wait_until="domcontentloaded")
                        await page.wait_for_timeout(3000)

                        selector = target_cfg.get("target")
                        mode = target_cfg.get("mode", "css")

                        if selector:
                            query = (
                                f"#{selector}" if mode == "id"
                                else f".{selector}" if mode == "class"
                                else selector
                            )
                            content = await page.eval_on_selector(query, "el => el.innerText")
                        else:
                            content = await page.content()

                        table = parse_gold_table(content)
                        df = clean_dataframe(table)
                        records = df.replace({np.nan: None}).to_dict("records")

                        results.append({
                            "status": "success",
                            "name": target_cfg.get("name"),
                            "type": "HTML",
                            "data": records
                        })
                    except Exception as e:
                        results.append({
                            "status": "error",
                            "url": url,
                            "message": str(e)
                        })
            finally:
                await browser.close()

        return results

    results = asyncio.run(scrape_pages())

    return jsonify({
        "timestamp": datetime.utcnow().isoformat(),
        "results": results
    })
