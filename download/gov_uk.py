# https://www.gov.uk/api/search.json?filter_content_store_document_type=press_release&filter_first_published_at=from:2026-09-01,to:2026-09-30&count=0
# {"results":[],"total":268,"start":0,"aggregates":{},"suggested_queries":[],"suggested_autocomplete":[],"es_cluster":"A"}

# https://www.gov.uk/api/search.json?filter_content_store_document_type=press_release&filter_first_published_at=from:2026-09-01,to:2026-09-30&count=N
# {"results":
# [
# {...},
# ...
# {..} ],
# "total":268,"start":0,"aggregates":{},"suggested_queries":[],"suggested_autocomplete":[],"es_cluster":"A"}

import json
from pathlib import Path
from typing import Any
import time
import urllib.error
from datetime import date

from http_client import fetch_json
from html_text import get_text
from date_ranges import get_months
from storage import save_json, read_jsonl, append_jsonl

ROOT_DIR = Path(__file__).resolve().parent.parent
BASE = ROOT_DIR / "download"
DATA_DIR = ROOT_DIR / "data"


def link_titles(item: dict[str, Any], key: str) -> list[str]:
    '''
    En la respuesta de la API, links agrupa los elementos relacionados con la noticia: 
    organismos, temas, personas, cargos y gobierno. Cada grupo es una lista de objetos
    con muchos campos, de los que solo interesa el nombre, que está en title.
    '''
    links = item.get("links") or {}
    return [x["title"] for x in links.get(key, []) if isinstance(x, dict) and x.get("title")]


def extract_uk_gov_data(news_data: dict[str, Any]) -> dict[str, Any]:
    details = news_data.get("details") or {}
    change_history = details.get("change_history") or []
    body = details.get("body") or ""

    return {
        "id": news_data.get("content_id"),
        "source": "govuk",
        "published_at": news_data.get("first_published_at"),
        "updated_at": news_data.get("public_updated_at"),
        "change_history": [{"date": c.get("public_timestamp"), "note": c.get("note")} for c in change_history if isinstance(c, dict)],
        "url": "https://www.gov.uk" + str(news_data.get("base_path") or ""),
        "document_type": news_data.get("document_type"),
        "title": news_data.get("title"),
        "description": news_data.get("description"),
        "text": get_text(body),
        "organisations": link_titles(news_data, "organisations"),
        "taxons": link_titles(news_data, "taxons"),
        "people": link_titles(news_data, "people"),
        "roles": link_titles(news_data, "roles"),
        "government": link_titles(news_data, "government"),
        "withdrawn_notice": news_data.get("withdrawn_notice") or None,
        "license": "OGL v3.0",
        "downloaded_at": news_data.get("downloaded_at")
    }

if __name__ == "__main__":
    months = get_months("2025-02-01", "2026-09-30")
    raw_download_path = DATA_DIR / "gov_uk" / "raw"
    content_download_path = DATA_DIR / "gov_uk" / "content"
    news_download_path = DATA_DIR / "gov_uk" / "news"
    name = "gov_uk"

    for month in months:
        
        url = (
                "https://www.gov.uk/api/search.json"
                "?filter_content_store_document_type=press_release"
                "&filter_content_store_document_type=news_story"
                "&filter_content_store_document_type=world_news_story"
                "&filter_content_store_document_type=speech"
                f"&filter_first_published_at=from:{month['from']},to:{month['to']}"
                "&order=public_timestamp"
                "&count=1500"
                )
        current_name = name + "_" + month['from']

        # Se descarga y guardan los enlaces de las noticias
        raw_path = raw_download_path / f"{current_name}.json"
        if raw_path.exists():
            results = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            results = fetch_json(url)["results"]
            save_json(current_name, results, raw_download_path)

        # Se descarga y guardan el contenido de las noticias
        content_path = Path(content_download_path) / f"{current_name}.jsonl"
        content_path.parent.mkdir(parents=True, exist_ok=True)

        done = {p.get("search_link") or p["base_path"] for p in read_jsonl(content_path)}
        failed = []
        for r in results:
            if r["link"] in done:
                continue
            try:
                item = fetch_json("https://www.gov.uk/api/content" + r["link"])
            except (urllib.error.URLError, TimeoutError) as e:
                failed.append({"link": r["link"], "error": str(e)})
                continue
            item["search_link"] = r["link"]
            item["downloaded_at"] = date.today().isoformat()
            append_jsonl(content_path, item)
            time.sleep(0.2)
        if failed:
            save_json(current_name + "_failed", failed, content_download_path)

        # Se extraen los datos de interés y se guardan en un archivo JSONL
        news_path = Path(news_download_path) / f"{current_name}.jsonl"
        news_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_list = read_jsonl(content_path)
        with news_path.open("w", encoding="utf-8") as f:
            for data in jsonl_list:
                f.write(json.dumps(extract_uk_gov_data(data), ensure_ascii=False) + "\n")

        print(f"{current_name}: {len(jsonl_list)} piezas, {len(failed)} fallos")