"""Fetch FRESH docs (offset beyond the training corpus) from the 5 Addendum-7
sources for doc-level generalization eval."""

import json
import urllib.request
from pathlib import Path

SOURCES = [
    ("wikimedia/wikipedia", "20231101.id", 2400, 60),
    ("allenai/c4", "id", 2400, 60),
    ("HuggingFaceFW/fineweb-2", "ind_Latn", 1200, 60),
    ("wikimedia/wikipedia", "20231101.en", 2400, 60),
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", 1600, 60),
]

out = Path("/tmp/byva_sft_v1/fresh_docs.jsonl")
count = 0
with out.open("w", encoding="utf-8") as handle:
    for dataset, config, offset, take in SOURCES:
        url = (
            f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
            f"&config={config}&split=train&offset={offset}&length={take}"
        )
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.loads(response.read())
            rows = payload.get("rows", [])
            for row in rows:
                row = row.get("row", row)
                text = row.get("text") or ""
                if len(text.strip()) < 200:
                    continue
                handle.write(json.dumps({
                    "source": f"{dataset}/{config}",
                    "offset": offset,
                    "text": text,
                }, ensure_ascii=False) + "\n")
                count += 1
            print(f"{dataset}/{config}: {len(rows)} rows fetched", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"{dataset}/{config}: FAILED {error}", flush=True)
print(f"total fresh docs: {count}")
