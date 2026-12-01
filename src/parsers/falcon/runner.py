import gc, time, cv2, torch
from PIL import Image

from falcon_perception import OCR_MODEL_ID, load_and_prepare_model, setup_torch_config
from falcon_perception.data import ImageProcessor, load_image
from falcon_perception.paged_ocr_inference import OCRInferenceEngine
from utils import render_to_images, merge_results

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
                n_pages=512,
                capture_cudagraph=True,
                kernel_options=kernel_options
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
def parse_with_falcon(filepath: str, use_layout: bool=False) -> dict:
    """Парсинг через FalconOCR"""
    engine = get_engine()
    pages = render_to_images(filepath, max_width=1280)

    page_nums = [page_num for page_num, _ in pages]
    pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for _, img in pages]
    if not pil_images:
        return merge_results([])

    t0 = time.perf_counter()

    if use_layout:
        results = engine.generate_with_layout(images=pil_images, max_new_tokens=3072, use_tqdm=True, max_image_size=1280)
        chunk_results = [
            (page_num, "\n".join(e["text"] for e in elements if e["text"]).strip())
            for page_num, elements in zip(page_nums, results)
        ]

    else:
        texts = engine.generate_plain(images=pil_images, use_tqdm=True, max_new_tokens=3072, max_image_size=1280)
        print("FALCON CHUNKS:", [len(t or "") for t in texts], "SUM:", sum(len(t or "") for t in texts), flush=True)
        chunk_results = [(page_num, text or "") for page_num, text in zip(page_nums, texts)]

    print(f"FalconOCR: {len(pil_images)} стр. за {time.perf_counter() - t0:.1f} сек", flush=True)
    return merge_results(chunk_results)