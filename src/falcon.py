"""Falcon OCR — single-image inference.

Run OCR on one image using either plain (full-page) or layout (region-level)
mode.  If no image is provided, a sample is loaded from OCRBench-v2.

Usage
-----
    python run_ocr_single.py
    python run_ocr_single.py --image document.png
    python run_ocr_single.py --image document.png --task ocr_layout
    python run_ocr_single.py --hf-local-dir ./my_ocr_export/
"""

from pathlib import Path
from typing import Literal

import torch
import tyro
import time

from falcon_perception import OCR_MODEL_ID, load_and_prepare_model, setup_torch_config
from falcon_perception.data import ImageProcessor, load_image
from falcon_perception.paged_ocr_inference import OCRInferenceEngine

setup_torch_config()


@torch.inference_mode()
def main(
    image_dir: str,
    task: Literal["ocr_plain", "ocr_layout"] = "ocr_plain",
    hf_model_id: str | None = None,
    hf_revision: str = "main",
    hf_local_dir: str | None = None,
    device: str | None = None,
    dtype: Literal["bfloat16", "float", "float32"] = "bfloat16",
    flex_attn_safe: bool = True,
    out_dir: str = "./outputs/",
    compile: bool = False,
    cudagraph: bool = False,
):
    kernel_options = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1} if flex_attn_safe else None

    model, tokenizer, model_args = load_and_prepare_model(
        hf_model_id=hf_model_id or OCR_MODEL_ID,
        hf_revision=hf_revision,
        hf_local_dir=hf_local_dir,
        device=device,
        dtype=dtype,
        compile=compile,
    )

    image_processor = ImageProcessor(patch_size=384, merge_size=1)
    engine = OCRInferenceEngine(
        model,
        tokenizer,
        image_processor,
        capture_cudagraph=cudagraph,
        kernel_options=kernel_options,
    )

    image_files = []
    for p in sorted(Path(image_dir).iterdir()):
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            image_files.append(p)

    all_texts = []
    batch_size = 6
    all_texts = []

    for i in range(0, len(image_files), batch_size):
        batch_paths = image_files[i : i + batch_size]
        batch_imgs = [load_image(str(p)).convert("RGB") for p in batch_paths]
        print(f"--> Батч {i + 1}-{i + len(batch_imgs)} из {len(image_files)}...", flush=True)
        t0 = time.perf_counter()

        if task == "ocr_layout":
            results = engine.generate_with_layout(images=batch_imgs, use_tqdm=True)
            for elements in results:
                page_text = "\n".join(e["text"] for e in elements if e["text"]).strip()
                if page_text:
                    all_texts.append(page_text)
        else:
            texts = engine.generate_plain(images=batch_imgs, use_tqdm=True)
            for text in texts:
                if text and text.strip():
                    all_texts.append(text.strip())

        dt = time.perf_counter() - t0
        print(f"<-- Батч готов за {dt:.1f} сек", flush=True)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "result.md").write_text("\n\n".join(all_texts), encoding="utf-8")
    print(f"Готово! Обработано страниц: {len(image_files)}")


if __name__ == "__main__":
    tyro.cli(main)