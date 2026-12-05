from pathlib import Path
import cv2
from utils import render_to_images

out = Path("benchmark/pages")

for f in sorted(Path("benchmark_materials").rglob("*")):
    if f.is_file() and ":" not in f.name:
        doc_dir = out / f.name
        doc_dir.mkdir(parents=True, exist_ok=True)
        try:
            for pnum, img in render_to_images(str(f), max_width=1600):
                cv2.imwrite(str(doc_dir / f"page_{pnum:03d}.png"), img)
        except Exception as e:
            print(f"Пропущен {f.name}: {e}")