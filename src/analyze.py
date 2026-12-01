import json
from pathlib import Path
from statistics import median

RESULTS_DIR = Path("results")

stats = {}
engines = []

for path in sorted(RESULTS_DIR.rglob("*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "metadata" not in data:
        continue

    metadata = data["metadata"]
    fname = metadata["filename"]
    engine = metadata["engine_used"]
    if engine not in engines:
        engines.append(engine)

    markdown = data["markdown"].strip()
    tables_count = sum(1 for ln in markdown.splitlines() if "---" in ln and "|" in ln and set(ln.strip()) <= set("|-: "))
    has_tables = tables_count > 0
    vram_raw = str(metadata.get("peak_vram_mb") or "0")
    vram = int(vram_raw.split()[0])

    stats.setdefault(fname, {})[engine] = {
        "chars": len(markdown),
        "tables": tables_count,
        "has_tables": has_tables,
        "pages": max(1, len(data.get("pages", [])) or metadata.get("pages_count") or 1),
        "sec": metadata["latency_sec"],
        "vram": vram
    }

lines = [
    "## По движкам\n",
    "| Движок | Файлов | Медиана сек на файл| Ср. Стр/сек | Всего сек | Пик VRAM (МБ) |",
    "| --- | --- | --- | --- | --- | --- |",
]

for engine in engines:
    rows = [row[engine] for row in stats.values() if engine in row and row[engine]["chars"] > 100]
    if not rows:
        continue
    total_sec = round(sum(v["sec"] for v in rows), 1)
    med_fps = round(median([v["sec"] for v in rows]), 2)
    pps = round(sum(v["pages"] for v in rows) / total_sec, 2) if total_sec else 0
    peak_vram = max(v["vram"] for v in rows)
    lines.append(f"| {engine} | {len(rows)} | {med_fps} | {pps} | {total_sec} | {peak_vram} |")

lines += [
    "\n## По файлам\n",
    "| Файл | " + " | ".join(engines) + " |",
    "| --- | " + " | ".join(["---"] * len(engines)) + " |"
]

for fname in sorted(stats):
    row = stats[fname]
    vals = list(row.values())
    med = median([v["chars"] for v in vals]) if vals else 0
    any_tables = any(v["has_tables"] for v in vals)

    cells = []
    for engine in engines:
        v = row.get(engine)
        if not v:
            cells.append("-")
            continue
        flag = ""
        if v["chars"] == 0:
            flag = "ПУСТО"
        elif med and v["chars"] < med * 0.6:
            flag = "СЛИШКОМ МАЛО ТЕКСТА"
        elif med and v["chars"] > med * 1.6 and v["chars"] - med > 300:
            flag = "СЛИШКОМ МНОГО ТЕКСТА"
        elif any_tables and not v["has_tables"]:
            flag = "НЕТ ТАБЛ"
        cells.append(f"{v['chars']} симв / {v['tables']} табл / {v['sec']}s / {v['vram']} MB   {flag}")

    lines.append(f"| {fname} | " + " | ".join(cells) + " |")


report = "\n".join(lines)
benchmark_folder = Path("benchmark")
benchmark_folder.mkdir(exist_ok=True)
(benchmark_folder / "report.md").write_text(report, encoding="utf-8")