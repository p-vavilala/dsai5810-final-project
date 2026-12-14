"""Hand-check sheet: a stratified sample of eval claims for a human to confirm or fix.

    uv run python -m src.handcheck write-review  # cross-check disagreements + spot checks
    uv run python -m src.handcheck serve         # one-claim-at-a-time page on localhost
    uv run python -m src.handcheck read     # data/claims/gold.jsonl + agreement report

In the `human_label` column write OK when the generated label is right, or the correct
label (SUPPORTED, EXAGGERATED, CONTRADICTED, NOT_ENOUGH_INFO), or DROP for a broken claim.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

from src.judge import LABELS

PER_LABEL = 25
SEED = 5810
COLUMNS = [
    "id",
    "paper",
    "claim",
    "label",
    "second_label",
    "source_sentence",
    "explanation",
    "human_label",
]


def sample(claims: list[dict], per_label: int = PER_LABEL, seed: int = SEED) -> list[dict]:
    """Up to per_label claims of each label, spread over papers, in a shuffled order."""
    rng = random.Random(seed)
    picked = []
    for lab in LABELS:
        pool = [(i, c) for i, c in enumerate(claims) if c["label"] == lab]
        picked += rng.sample(pool, min(per_label, len(pool)))
    rng.shuffle(picked)
    return [{"id": i, **c} for i, c in picked]


def review_sample(claims: list[dict], second: list[str | None], ids: list[int]) -> list[dict]:
    """Claims picked by the cross-check, with the second labeler's answer attached."""
    picked = [{"id": i, **claims[i], "second_label": second[i]} for i in ids]
    random.Random(SEED).shuffle(picked)
    return picked


def to_rows(picked: list[dict]) -> list[dict]:
    return [
        {
            "id": c["id"],
            "paper": c["title"],
            "claim": c["claim"],
            "label": c["label"],
            "source_sentence": c.get("source_sentence") or "",
            "explanation": c.get("explanation", ""),
            "second_label": c.get("second_label") or "",
            "human_label": "",
        }
        for c in picked
    ]


def resolve(rows: list[dict]) -> tuple[list[dict], dict]:
    """Apply human labels. Returns (gold rows, agreement stats). Blank rows are skipped."""
    gold, agree, changed, dropped, blank = [], 0, 0, 0, 0
    for r in rows:
        mark = r["human_label"].strip().upper()
        if not mark:
            blank += 1
        elif mark == "DROP":
            dropped += 1
        elif mark == "OK" or mark == r["label"]:
            agree += 1
            gold.append({**r, "gold_label": r["label"]})
        elif mark in LABELS:
            changed += 1
            gold.append({**r, "gold_label": mark})
        else:
            raise ValueError(f"row {r['id']}: unknown mark {r['human_label']!r}")
    checked = agree + changed + dropped
    stats = {
        "checked": checked,
        "agree": agree,
        "changed": changed,
        "dropped": dropped,
        "blank": blank,
        "agreement": agree / checked if checked else 0.0,
    }
    return gold, stats


def apply_answer(rows: list[dict], row_id: str, mark: str) -> list[dict]:
    """Set one row's human_label; rejects unknown ids and marks."""
    if mark.upper() not in {"OK", "DROP", *LABELS}:
        raise ValueError(f"unknown mark {mark!r}")
    for r in rows:
        if str(r["id"]) == str(row_id):
            r["human_label"] = mark.upper()
            return rows
    raise KeyError(row_id)


def serve(sheet: Path, port: int = 8765) -> None:  # pragma: no cover - local UI
    """One-claim-at-a-time page on localhost; every answer is written back to the CSV."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    page = Path(__file__).with_name("handcheck_page.html").read_text()

    def read_rows() -> list[dict]:
        with open(sheet, newline="") as f:
            return list(csv.DictReader(f))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = page.replace("__ROWS__", json.dumps(read_rows())).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rows = apply_answer(read_rows(), data["id"], data["human_label"])
            with open(sheet, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    print(f"hand check at http://localhost:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main(argv: list[str]) -> None:  # pragma: no cover - file I/O wrapper
    claims_dir = Path("data/claims")
    sheet = claims_dir / "handcheck.csv"
    if argv[:1] == ["write-review"]:
        from src.crosscheck import review_ids

        claims = [json.loads(x) for x in (claims_dir / "eval.jsonl").read_text().splitlines()]
        second = [
            json.loads(x)["second_label"]
            for x in (claims_dir / "crosscheck.jsonl").read_text().splitlines()
        ]
        picked = review_sample(claims, second, review_ids(claims, second))
        with open(sheet, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(to_rows(picked))
        print("wrote", sheet, len(picked), "claims")
    elif argv[:1] == ["write"]:
        claims = [json.loads(x) for x in (claims_dir / "eval.jsonl").read_text().splitlines()]
        with open(sheet, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(to_rows(sample(claims)))
        print("wrote", sheet)
    elif argv[:1] == ["read"]:
        with open(sheet, newline="") as f:
            gold, stats = resolve(list(csv.DictReader(f)))
        (claims_dir / "gold.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
        Path("results/handcheck_agreement.json").write_text(json.dumps(stats, indent=1))
        print(stats)
    elif argv[:1] == ["serve"]:
        serve(sheet)
    else:
        print(__doc__)


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
