import ollama, cv2
from common import render_to_images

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


def parse_with_ollama(filepath: str, model: str = "Qwen3-VL-4B-Instruct:Q8_0") -> dict:
    """Парсинг через VLM в ollama"""
    global last_model
    if last_model is not None and last_model != model:
        unload()
    last_model = model
    
    pages = render_to_images(filepath)
    full_markdown_parts = []

    prompt = (
        "Перепиши весь текст и все таблицы с этого изображения в чистый Markdown. "
        "Сохраняй исходный язык (русский/английский), ничего не придумывай и не добавляй комментариев от себя."
    )

    while pages:
        img = pages.pop(0)
        _, buffer = cv2.imencode(".png", img)

        response = ollama.generate(
            model=model,
            prompt=prompt,
            images=[buffer.tobytes()]
        )
        page_text = response["response"].strip()
        if page_text:
            full_markdown_parts.append(page_text)

    return {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": []
    }