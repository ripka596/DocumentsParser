import ollama, cv2
from utils import render_to_images, merge_results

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


def parse_with_ollama(filepath: str, model: str = "Qwen3-VL-4B-Instruct:Q8_0", think: bool | None = None) -> dict:
    """Парсинг через VLM в ollama"""
    global last_model
    if last_model is not None and last_model != model:
        unload()
    last_model = model
    
    pages = render_to_images(filepath, max_width=1280)
    chunk_results = []

    prompt = (
        "Перепиши весь текст и все таблицы с этого изображения в чистый Markdown. "
        "Сохраняй исходный язык (русский/английский), ничего не придумывай и не добавляй комментариев от себя."
    )

    while pages:
        page_num, img = pages.pop(0)
        _, buffer = cv2.imencode(".png", img)

        response = ollama.generate(
            model=model,
            prompt=prompt,
            images=[buffer.tobytes()],
            think=think
        )

        chunk_results.append((page_num, response["response"]))

    return merge_results(chunk_results)