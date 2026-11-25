import json, sys
from pathlib import Path

TELEOCR_DIR = Path.home() / "TeleOCR"
sys.path.insert(0, str(TELEOCR_DIR))

import TeleOCR.config as CONFIG # type: ignore
import infer # type: ignore

def main():
    CONFIG.update([
        "model_path=StarDoc-AI/TeleOCR",
        "BACKEND=vllm-engine",
        "LAYOUT_MODE=Detection",
        "GPU_MEMORY_UTILIZATION=0.75"
    ])

    print("__TELEOCR_READY__", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            task = json.loads(line)
            CONFIG.LAYOUT_MODE = task.get("layout_mode", "Detection")
            in_dir = Path(task["image_dir"])
            out_dir = Path(task["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)

            image_paths = infer.get_image_paths(in_dir)
            infer.sync_main(image_paths, out_dir)
        except Exception as e:
            print("Ошибка в TeleOCR runner: ", e, file=sys.stderr, flush=True)
        finally:
            print("__TELEOCR_DONE__", flush=True)

if __name__ == "__main__":
    main()