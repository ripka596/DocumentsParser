import paddle, cv2, gc, json, sys
from paddleocr import PPStructureV3, PaddleOCR # type: ignore
from pathlib import Path


paddle_engines = {}
ocr_engines = {}

def get_paddle_engine(lang: str) -> PPStructureV3:
    """Выбор табличного движка"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in paddle_engines:
        paddle_engines[target_lang] = PPStructureV3(
        lang=target_lang,
        device="gpu",
        use_formula_recognition=False,
        text_det_limit_side_len=1500,
        use_seal_recognition=False,
        text_det_unclip_ratio=1.25,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )
    return paddle_engines[target_lang]


def get_ocr_engine(lang: str) -> PaddleOCR:
    """Выбор движка OCR"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in ocr_engines:
        ocr_engines[target_lang] = PaddleOCR(
        lang=target_lang,
        device="gpu",
        text_det_box_thresh=0.5,
        text_det_unclip_ratio=1.68,
        text_det_limit_side_len=1500,
        text_recognition_batch_size=16,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )
    return ocr_engines[target_lang]


def parse_with_paddle(image_dir: str, out_dir: str, lang: str = 'auto', batch_size: int = 4):
    """Парсинг через Paddle"""
    structure_engine = get_paddle_engine(lang)
    ocr_engine = get_ocr_engine(lang)

    image_files = []
    for p in sorted(Path(image_dir).iterdir()):
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            image_files.append(p)

    pages_data = []

    def sorting(item):
        return item[0]

    
    for start in range(0, len(image_files), batch_size):
        batch_files = image_files[start:start+batch_size]
        batch_imgs = []
        valid_files = []

        for img_path in batch_files:
            img = cv2.imread(str(img_path))
        
            if img is not None:
                batch_imgs.append(img)
                valid_files.append(img_path)

        if not batch_imgs:
            continue

        batch_items = []
        results = list(structure_engine.predict(batch_imgs))

        for img, res in zip(batch_imgs, results):
            page_items = []
            if isinstance(res, dict):

                table_y_coords = []
                for item in res.get("layout_det_res", {}).get("boxes", []):
                    if isinstance(item, dict) and str(item.get("label", "")).lower() == "table":
                        box = item.get("coordinate", [])
                        if len(box) >= 4:
                            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 255), -1)
                            table_y_coords.append(int(box[1]))


                tables_list = res.get("table_res_list", [])
                for i, table in enumerate(tables_list):
                    if isinstance(table, dict) and table.get("pred_html"):
                            y_pos = table_y_coords[i] if i < len(table_y_coords) else 0
                            page_items.append((y_pos, "table", table["pred_html"]))
        
            batch_items.append(page_items)


        ocr_results = list(ocr_engine.predict(batch_imgs))
        
        for img_path, page_items, res in zip(valid_files, batch_items, ocr_results):
            texts = res.get("rec_texts", [])
            polys = res.get("rec_polys", [])
            boxes = []
            
            for text, poly in zip(texts, polys):
                word = str(text).strip()
                if not word or not len(poly):
                    continue
                xs = [int(p[0]) for p in poly]
                ys = [int(p[1]) for p in poly]
                x = min(xs)
                y_center = (min(ys) + max(ys)) // 2
                h = max(10, max(ys) - min(ys))
                boxes.append((y_center, x, h, word))

            boxes.sort(key=sorting)

            line = []
            line_y, line_h = None, 0

            for y, x, h, word in boxes:
                if line_y is None or abs(y - line_y) <= max(line_h, h) * 0.6:
                    line.append((x, word))
                    if line_y is None:
                        line_y, line_h = y, h
                    else:
                        line_h = max(line_h, h)
                else:
                    line.sort(key=sorting)
                    text_line = " ".join(w for _, w in line)
                    page_items.append((line_y, "text", text_line))
                    line = [(x, word)]
                    line_y, line_h = y, h

            if line:
                line.sort(key=sorting)
                text_line = " ".join(w for _, w in line)
                page_items.append((line_y, "text", text_line))

            page_items.sort(key=sorting)
            if page_items:
                pages_data.append({
                    "file": img_path.name,
                    "items": [{"type": t, "content": c} for _, t, c in page_items]
                })

    gc.collect()
    paddle.device.cuda.empty_cache()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    (out_path / "result.json").write_text(
        json.dumps({"pages": pages_data}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def main():
    print("__READY__", flush=True)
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