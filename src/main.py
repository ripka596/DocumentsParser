from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from typing import Literal
import time, shutil, os, json, uvicorn
from schemas import Metadata, ParseResponse
from utils import detect_lang, is_scanned_pdf, is_scanned_pptx, start_vram_track, stop_vram_track, get_vram_mb

from parsers.docling.runner import parse_with_docling, unload as unload_docling
from parsers.paddle.PaddleOCR import parse_with_paddle, unload as unload_paddle
from parsers.falcon.runner import parse_with_falcon, unload as unload_falcon
from parsers.ollama.runner import parse_with_ollama, unload as unload_ollama
from parsers.teleocr.TeleOCR import parse_with_teleocr, unload as unload_teleocr


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

app = FastAPI(title="Document Parsing Service")
BASE_VRAM = get_vram_mb()

SOURCE_MAP = {
            "pdf": "pdf_page",
            "docx": "word_document",
            "pptx": "presentation_slide",
            "xlsx": "excel_sheet",
            "png": "image",
            "jpg": "image",
            "jpeg": "image"
        }

UNLOADERS = {
    "docling": unload_docling,
    "paddle": unload_paddle,
    "falcon": unload_falcon,
    "ollama": unload_ollama,
    "teleocr": unload_teleocr
}

QWEN3VL = "Qwen3-VL-4B-Instruct:Q8_0"
QWEN3_6_35B = "Qwen3.6-35B-A3B:UD-Q4_K_XL"
QWEN4_35B = "qwen4-35B-A3B:UD-Q4_K_XL"

def unload_all(exclude: str = None):
    if exclude in ("qwen3-VL", "qwen3.6-35B", "qwen4-35B"):
        exclude = "ollama"
    for name, fn in UNLOADERS.items():
        if name != exclude:
            fn()


@app.post("/unload")
def unload_models():
    """Выгрузка всех моделей"""
    global BASE_VRAM
    unload_all()
    BASE_VRAM = get_vram_mb()
    return {"status": "ok", "message": "Все модели выгружены из GPU"}


@app.post("/parse", response_model=ParseResponse)
def parse_document(
    file: UploadFile = File(...),
    engine: Literal["auto", "docling", "paddle", "falcon", "teleocr", "qwen3-VL", "qwen3.6-35B", "qwen4-35B"] = Query(
        "auto",
        description="Выбор парсера: auto (автоматически)"
    ),
    lang: Literal["auto", "ru", "en"] = Query(
        "auto",
        description="Язык: auto (определяется сам), ru или en"
    )
):
    start_time = time.perf_counter()
    temp_file_path = f"temp_{file.filename}"

    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        ext = file.filename.split(".")[-1].lower()
        if ext not in SOURCE_MAP:
            raise HTTPException(status_code=400, detail=f"Формат .{ext} не поддерживается")
        
        source_type = SOURCE_MAP.get(ext, "unknown")
        chosen_engine = engine

        vram = start_vram_track()
        if chosen_engine == "auto":
            if ext in ["png", "jpg", "jpeg"] or (ext == "pdf" and is_scanned_pdf(temp_file_path)) or (ext == "pptx" and is_scanned_pptx(temp_file_path)):
                chosen_engine = "paddle"
            else:
                chosen_engine = "docling"

        unload_all(exclude=chosen_engine) 

        base_name = os.path.splitext(file.filename)[0]
        sub_dir = os.path.join(RESULTS_DIR, source_type)
        images_dir = os.path.join(sub_dir, f"{base_name}_images")

        match chosen_engine:
            case "docling":
                parsed_data = parse_with_docling(temp_file_path, images_dir=images_dir)
            
                if engine == "auto" and ext in ["pdf", "pptx"] and len(parsed_data["markdown"].strip()) < 100: 
                    print("Docling не нашёл текста, проверка через PaddleOCR")
                    unload_docling()
                    parsed_data = parse_with_paddle(temp_file_path, lang=lang)
                    chosen_engine = "paddle"

            case "paddle":
                parsed_data = parse_with_paddle(temp_file_path, lang=lang)

            case "qwen3-VL":
                parsed_data = parse_with_ollama(temp_file_path, model=QWEN3VL)

            case "qwen3.6-35B":
                parsed_data = parse_with_ollama(temp_file_path, model=QWEN3_6_35B, think=False)

            case "qwen4-35B":
                parsed_data = parse_with_ollama(temp_file_path, model=QWEN4_35B, think=False)

            case "falcon":
                parsed_data = parse_with_falcon(temp_file_path)

            case "teleocr":
                parsed_data = parse_with_teleocr(temp_file_path)    

        final_lang = detect_lang(parsed_data["markdown"]) if lang == "auto" else lang
        latency = round(time.perf_counter() - start_time, 3)

        os.makedirs(sub_dir, exist_ok=True)
        json_save_path = os.path.join(sub_dir,  f"{base_name}_{chosen_engine}.json")
        md_save_path = os.path.join(sub_dir, f"{base_name}_{chosen_engine}.md")

        peak_vram_mb = max(0, stop_vram_track(vram) - BASE_VRAM)
        response = ParseResponse(
            markdown=parsed_data["markdown"],
            pages=parsed_data["pages"],
            tables_structure=parsed_data["tables"],
            metadata=Metadata(
                source_type=source_type,
                filename=file.filename,
                engine_used=chosen_engine,
                language=final_lang,
                latency_sec=latency,
                pages_count=len(parsed_data["pages"]),
                peak_vram_mb=f"{peak_vram_mb} MB",
                saved_to=json_save_path
            )
        )

        with open(json_save_path, "w", encoding="utf-8") as f_json:
            json.dump(response.model_dump(), f_json, ensure_ascii=False, indent=2)
        with open(md_save_path, "w", encoding="utf-8") as f_md:
            f_md.write(parsed_data["markdown"])

        return response

    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    uvicorn.run('main:app', app_dir="src", port=8000, reload=True, reload_dirs=["src"], reload_excludes=["src/parsers/paddle/.venv_paddle"])