import paddle, cv2, gc, json, sys, pandas as pd
from io import StringIO
from paddleocr import PPStructureV3, PaddleOCR # type: ignore
from pathlib import Path
from common import render_to_images, htmlTable_to_markdown

paddle_engines = {}
ocr_engines = {}

def create_structure_engine(lang: str) -> PPStructureV3:
    return PPStructureV3(
        lang=lang,
        device="gpu",
        use_formula_recognition=False,
        use_seal_recognition=False,
        text_det_unclip_ratio=1.25,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def create_ocr_engine(lang: str) -> PaddleOCR:
    return PaddleOCR(
        lang=lang,
        device="gpu",
        text_det_box_thresh=0.5,
        text_det_unclip_ratio=1.68,
        text_det_limit_side_len=1500,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def get_paddle_engine(lang: str) -> PPStructureV3:
    """Выбор табличного движка"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in paddle_engines:
        paddle_engines[target_lang] = create_structure_engine(target_lang)
    return paddle_engines[target_lang]


def get_ocr_engine(lang: str) -> PaddleOCR:
    """Выбор движка OCR"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in ocr_engines:
        ocr_engines[target_lang] = create_ocr_engine(target_lang)
    return ocr_engines[target_lang]


def parse_with_paddle(image_dir: str, out_dir: str, lang: str = 'auto'):
    """Парсинг через Paddle"""
    structure_engine = get_paddle_engine(lang)
    ocr_engine = get_ocr_engine(lang)

    image_files = []
    for p in sorted(Path(image_dir).iterdir()):
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            image_files.append(p)

    full_markdown_parts = []
    tables_data = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        if img.shape[1] < 1800:
            img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)

        page_items = []
        results = structure_engine.predict(img)

        for res in results:
            if not isinstance(res, dict):
                continue

            table_y_coords = []
            for item in res.get("layout_det_res", {}).get("boxes", []):
                if isinstance(item, dict) and "table" in str(item.get("label", "")).lower():
                    box = item.get("coordinate", [])
                    if len(box) >= 4:
                        cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 255), -1)
                        table_y_coords.append(int(box[1]))

            tables_list = res.get("table_res_list", [])
            for i in range(len(tables_list)):
                table = tables_list[i]
                if isinstance(table, dict) and table.get("pred_html"):
                        parsed = htmlTable_to_markdown(table.get("pred_html"))
                        tables_data.append(parsed["structure"])
                        y_pos = table_y_coords[i] if i < len(table_y_coords) else 0
                        page_items.append([y_pos, "\n" + parsed["markdown"] + "\n"])

        ocr_results = ocr_engine.predict(img)
        for res in ocr_results:
            texts = res.get("rec_texts", [])
            polys = res.get("rec_polys", [])
            current_line = []
            line_y = None

            for i in range(len(texts)):
                word = str(texts[i].strip())
                if not word:
                    continue
                y = int(polys[i][0][1]) if i < len(polys) else 0

                if line_y is None or abs(y-line_y) <= 20:
                    current_line.append(word)
                    if line_y is None:
                        line_y = y
                else:
                    page_items.append([line_y, " ".join(current_line)])
                    current_line = [word]
                    line_y = y

            if current_line:
                page_items.append([line_y, " ".join(current_line)])

        def get_y(item):
            return item[0]
        
        page_items.sort(key=get_y)

        page_text = "\n".join(text for _, text in page_items).strip()
        if page_text:
            full_markdown_parts.append(page_text)

        del img, results, ocr_results
        gc.collect()
        paddle.device.cuda.empty_cache()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    result_data = {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": tables_data
    }

    (out_path / "result.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def main():
    print("__PADDLE_READY__", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            task = json.loads(line)
            parse_with_paddle(task["image_dir"], task["out_dir"], task.get("lang", "auto"))
        except Exception as e:
            print("Ошибка Paddle runner: ", e, file=sys.stderr, flush=True)
        finally:
            print("__PADDLE_DONE__", flush=True)

if __name__ == "__main__":
    main()