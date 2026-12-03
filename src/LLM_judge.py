import json, random, cv2, ollama
from loguru import logger
from typing_extensions import Literal
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError
from utils import render_to_images

logger.add("benchmark/logs/judge_{time:YYYYMMDD_HHmmss}.log", encoding="utf-8")

MODEL = "gemma4:26b-a4b-it-qat"

ScoreVal = Literal[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

class VariantScore(BaseModel):
    variant: str
    score: list[ScoreVal] = Field(min_length=3, max_length=3)


class JudgeOutput(BaseModel):
    results: list[VariantScore]
    comment: str = Field(min_length=5)


orig_files = {p.name: p for p in Path("benchmark_materials").rglob("*") if p.is_file()}
docs = {}
for p in sorted(Path("results").rglob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if len(d["markdown"].strip()) > 100:
        docs.setdefault(d["metadata"]["filename"], {})[d["metadata"]["engine_used"]] = d

scores = {}
details = []

for fname, eng_map in sorted(docs.items()):
    if fname != "2611.20440v1.pdf":
        continue
    if len(eng_map) < 2 or fname not in orig_files:
        continue

    page_imgs = {}
    for pnum, img in render_to_images(str(orig_files[fname]), max_width=1280):
        if pnum not in page_imgs:
            _, buf = cv2.imencode(".png", img)
            page_imgs[pnum] = buf.tobytes()

    for pnum, img_bytes in sorted(page_imgs.items()):
        if pnum not in [16, 17]:
            continue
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
            system="Сравни изображение страницы с вариантами распознавания. Для каждого варианта верни ровно 3 оценки от 0 до 10 в массиве score: [текст, цифры, таблицы]. В поле comment верни краткий комментарий на русском.",
            prompt="\n\n".join(blocks),
            images=[img_bytes],
            format=JudgeOutput.model_json_schema(),
            options={"num_ctx": 32768, "num_predict": 8192, "temperature": 0.1, "repeat_penalty": 1.15},
        )
        try:
            parsed = JudgeOutput.model_validate_json(res["response"])
        except ValidationError as e:
            logger.error(f"Ошибка валидации на {fname} стр. {pnum}: {e}")
            continue

        mapped = {labels[x.variant.strip().upper()]: x.score for x in parsed.results if x.variant.strip().upper() in labels}
        for eng, sc in mapped.items():
            scores.setdefault(eng, []).append(sc)

        line = f"- **{fname} (стр. {pnum})**: {mapped} — {parsed.comment}"
        details.append(line)
        logger.info(line)

ollama.generate(model=MODEL, keep_alive=0)

lines = [
    "| Движок | Страниц | Текст | Цифры | Таблицы | Ср. балл |",
    "| --- | --- | --- | --- | --- | --- |",
]
for eng, vals in scores.items():
    t_avg, n_avg, tbl_avg = (round(sum(col) / len(vals), 2) for col in zip(*vals))
    total_avg = round((t_avg + n_avg + tbl_avg) / 3, 2)
    lines.append(f"| {eng} | {len(vals)} | {t_avg} | {n_avg} | {tbl_avg} | {total_avg} |")

report = "\n".join(lines) + "\n\n## Детали\n\n" + "\n".join(details)
Path("benchmark/judge_report.md").write_text(report, encoding="utf-8")