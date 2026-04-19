# confusion (6) and nervousness (19) are the GoEmotions indices that map to hesitation.
# using human-annotated labels directly — no hand-crafted keyword rules.
import json
import os
import requests

SAVE_PATH = os.path.join(os.path.dirname(__file__), "goemotions.json")

BASE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "master/goemotions/data/"
)
FILES = ["train.tsv", "dev.tsv", "test.tsv"]

CONFUSION_IDX = 6
NERVOUSNESS_IDX = 19
HESITATION_INDICES = {CONFUSION_IDX, NERVOUSNESS_IDX}


def _parse_tsv(content: str) -> list[dict]:
    rows = []
    for line in content.strip().splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        text = parts[0].strip()
        emotion_ids = [int(x) for x in parts[1].split(",")]
        label = int(bool(HESITATION_INDICES & set(emotion_ids)))
        rows.append({"text": text, "emotions": emotion_ids, "label": label})
    return rows


def main():
    if os.path.exists(SAVE_PATH):
        print(f"[download] Data already at {SAVE_PATH}, skipping.")
        return

    all_rows = []
    for fname in FILES:
        url = BASE_URL + fname
        print(f"[download] Fetching {url} ...")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        rows = _parse_tsv(resp.text)
        print(f"           {len(rows)} rows  |  {fname}")
        all_rows.extend(rows)

    pos = sum(r["label"] for r in all_rows)
    print(
        f"\n[download] Total: {len(all_rows)} rows | "
        f"hesitation=1: {pos} ({100 * pos / len(all_rows):.1f}%)"
    )

    with open(SAVE_PATH, "w") as f:
        json.dump(all_rows, f)
    print(f"[download] Saved → {SAVE_PATH}")


if __name__ == "__main__":
    main()
