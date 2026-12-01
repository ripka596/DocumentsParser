import ollama, cv2
from utils import render_to_images, merge_results
from concurrent.futures import ThreadPoolExecutor

last_model = None

def unload():
    """Выгрузка модели ollama из видеопамяти"""
    global last_model
    if last_model is not None:
        try:
            ollama.generate(model=last_model, keep_alive=0)
            print(f"Ollama ({last_model}) выгружена из памяти", flush=True)
        except Exception:
            pass
        last_model = None


def parse_with_ollama(filepath: str, model: str = "Qwen3-VL-4B-Instruct:Q8_0", think: bool | None = None, max_workers: int = 1) -> dict:
    """Парсинг через VLM в ollama"""
    global last_model
    if last_model is not None and last_model != model:
        unload()
    last_model = model
    
    pages = render_to_images(filepath, max_width=1280)
    prompt = (
    "Перепиши весь текст с изображения в Markdown, а все таблицы — в виде HTML-тегов <table>...</table>. "
    "(каждую таблицу в отдельный тег <table>, пустые ячейки пиши как <td></td>). "
    "Сохраняй исходный язык и точные значения, выводи только содержимое документа без пояснений и без тегов markdown и html."
    )
    
    def parse_page(item):
        page_num, img = item
        _, buffer = cv2.imencode(".png", img)

        last_err = ""
        for temp, rep in ((0.2, 1.1), (0.6, 1.25)):
            try:
                response = ollama.generate(
                    model=model,
                    prompt=prompt,
                    images=[buffer.tobytes()],
                    think=think,
                    options={
                        "num_predict": 4096,
                        "num_ctx": 8192,
                        "temperature": temp,
                        "repeat_penalty": rep
                    }
                )
                return (page_num, response["response"])
            
            except ollama.ResponseError as e:
                last_err = str(e)
                print(f"Ollama стр {page_num} (temp={temp}): {e}", flush=True)
        
        return (page_num, f"[ОШИБКА ПАРСИНГА СТРАНИЦЫ {page_num}: {last_err}]")
    
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        chunk_results = list(pool.map(parse_page, pages))

    return merge_results(chunk_results)