import json, random, cv2, ollama
from pathlib import Path
from pydantic import BaseModel, Field
from utils import render_to_images

MODEL = "gemma4:26b-a4b-it-qat"


class VariantScore(BaseModel):
    variant: str
    score: float = Field(ge=1, le=10)


class JudgeOutput(BaseModel):
    results: list[VariantScore]
    comment: str = ""


orig_files = {p.name: p for p in Path("test_docs").rglob("*") if p.is_file()}
docs = {}
for p in sorted(Path("results").rglob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if len(d["markdown"].strip()) > 100:
        docs.setdefault(d["metadata"]["filename"], {})[d["metadata"]["engine_used"]] = d

scores = {}
details = []

for fname, eng_map in sorted(docs.items()):
    if len(eng_map) < 2 or fname not in orig_files:
        continue

    page_imgs = {}
    for pnum, img in render_to_images(str(orig_files[fname]), max_width=1280):
        if pnum not in page_imgs:
            _, buf = cv2.imencode(".png", img)
            page_imgs[pnum] = buf.tobytes()

    for pnum, img_bytes in sorted(page_imgs.items()):
        texts = {}
        for eng, d in eng_map.items():
            pg_map = {pg["page_number"]: pg["markdown"].strip() for pg in d.get("pages", [])}
            txt = pg_map.get(pnum, "")
            if len(txt) > 30:
                texts[eng] = txt[:5000]

        if len(texts) < 2:
            continue

        eng_list = list(texts)
        random.shuffle(eng_list)
        labels = {chr(65 + i): eng for i, eng in enumerate(eng_list)}
        blocks = [f"=== Вариант {k} ===\n{texts[eng]}" for k, eng in labels.items()]

        res = ollama.generate(
            model=MODEL,
            system="Сравни изображение страницы с вариантами распознавания и оцени каждый от 1 до 10 (текст, цифры, таблицы). Краткий comment на русском.",
            prompt="\n\n".join(blocks),
            images=[img_bytes],
            format=JudgeOutput.model_json_schema(),
            options={"num_ctx": 16384, "num_predict": 4096, "temperature": 0.2},
        )

        parsed = JudgeOutput.model_validate_json(res["response"])

        mapped = {labels[x.variant.strip().upper()]: x.score for x in parsed.results if x.variant.strip().upper() in labels}
        for eng, sc in mapped.items():
            scores.setdefault(eng, []).append(sc)

        line = f"- **{fname} (стр. {pnum})**: {mapped} — {parsed.comment}"
        details.append(line)
        print(line, flush=True)

ollama.generate(model=MODEL, keep_alive=0)

lines = ["| Движок | Страниц | Ср. балл |", "| --- | --- | --- |"]
for eng, vals in scores.items():
    lines.append(f"| {eng} | {len(vals)} | {round(sum(vals) / len(vals), 2)} |")

report = "\n".join(lines) + "\n\n## Детали\n\n" + "\n".join(details)
Path("results/judge_report.md").write_text(report, encoding="utf-8")