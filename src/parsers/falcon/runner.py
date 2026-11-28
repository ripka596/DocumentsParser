import gc, time, cv2, torch
from PIL import Image

from falcon_perception import OCR_MODEL_ID, load_and_prepare_model, setup_torch_config
from falcon_perception.data import ImageProcessor, load_image
from falcon_perception.paged_ocr_inference import OCRInferenceEngine
from common import render_to_images, merge_results

falcon_engine = None


def get_engine() -> OCRInferenceEngine:
    """Загрузка FalconOCR"""
    global falcon_engine
    if falcon_engine is None:
        setup_torch_config()
        kernel_options = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}
        model, tokenizer, model_args = load_and_prepare_model(
                hf_model_id=OCR_MODEL_ID,
                dtype="bfloat16",
                compile=True,
            )
        image_processor = ImageProcessor(patch_size=16, merge_size=1)
        falcon_engine = OCRInferenceEngine(
                model,
                tokenizer,
                image_processor,
                n_pages=128,
                capture_cudagraph=True,
                kernel_options=kernel_options,
            )
    return falcon_engine


def unload():
    """Выгрузка FalconOCR и очистка видеопамяти"""
    global falcon_engine
    if falcon_engine is not None:
        del falcon_engine
        falcon_engine = None
        gc.collect()
        torch.cuda.empty_cache()
        print("FalconOCR выгружен", flush=True)


@torch.inference_mode()
def parse_with_falcon(filepath: str, use_layout: bool=False, batch_size: int = 6) -> dict:
    """Парсинг через FalconOCR"""
    engine = get_engine()
    pages = render_to_images(filepath, max_width=1536)

    page_nums = [page_num for page_num, _ in pages]
    pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for _, img in pages]

    chunk_results = []
    for i in range(0, len(pil_images), batch_size):
        batch_images = pil_images[i: i+batch_size]
        batch_pages = page_nums[i:i+batch_size]
        t0 = time.perf_counter()

        if use_layout:
            results = engine.generate_with_layout(images=batch_images, use_tqdm=True)
            for page_num, elements in zip(batch_pages, results):
                text = "\n".join(e["text"] for e in elements if e["text"]).strip()
                chunk_results.append((page_num, text))

        else:
            texts = engine.generate_plain(images=batch_images, use_tqdm=True)
            for page_num, text in zip(batch_pages, texts):
                chunk_results.append((page_num, text or ""))

        dt = time.perf_counter() - t0
        print(f"FalconOCR: Батч {i+1}-{i+len(batch_images)}/{len(pil_images)} готов за {dt:.1f} сек", flush=True)

    return merge_results(chunk_results)