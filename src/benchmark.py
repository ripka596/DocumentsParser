import httpx
from pathlib import Path

API = "http://127.0.0.1:8000"
DOCS = Path("benchmark_materials")
ENGINES = {
    #"docling", 
    #"paddle", 
    "falcon", 
    #"teleocr", 
    #"qwen3-VL",
    #"qwen3.6-35B"
}
WARMUP_RUNS = 5
WARMUP_FILE = Path("benchmark_materials/pdf/table.pdf")

stats = {}

with httpx.Client(timeout=1800) as client:
    for engine in ENGINES:
        for _ in range(WARMUP_RUNS):
            with open(WARMUP_FILE, "rb") as f:
                client.post(f"{API}/parse", params={"engine": engine}, files={"file": (WARMUP_FILE.name, f)})

        for doc in sorted(DOCS.rglob("*")):
            if not doc.is_file():
                continue
            with open(doc, "rb") as f:
                result = client.post(f"{API}/parse", params={"engine": engine}, files={"file": (doc.name, f)})
            if result.status_code == 400:
                continue
            if result.status_code != 200:
                stats.setdefault(doc.name, {})[engine] = f"Ошибка {result.status_code}"
                continue

            data = result.json()
            metadata = data["metadata"]
            info = (len(data["markdown"].strip()), len(data["tables_structure"]), metadata["latency_sec"], metadata["peak_vram_mb"])
            stats.setdefault(doc.name, {})[engine] = info

    client.post(f"{API}/unload")