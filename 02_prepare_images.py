"""Clean, rename, and resize raw images before annotation.

Recommended workflow:
1. Download images from Kaggle into data/raw.
2. Manually remove irrelevant images if needed.
3. Run this script to create clean images in data/cleaned.
4. Import data/cleaned images into Label Studio and annotate them.

Example:
python scripts/02_prepare_images.py --input data/raw --output data/cleaned --size 1024 --limit 120
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(path: Path, block_size: int = 65536) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def resize_and_pad(img: Image.Image, size: int) -> Image.Image:
    """Resize image preserving aspect ratio, then pad to size x size."""
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    padded = Image.new("RGB", (size, size), (114, 114, 114))
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    padded.paste(img, (x, y))
    return padded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw", help="Folder with raw downloaded images")
    parser.add_argument("--output", default="data/cleaned", help="Folder for cleaned images")
    parser.add_argument("--size", type=int, default=1024, help="Output square image size")
    parser.add_argument("--limit", type=int, default=120, help="Maximum number of unique images to keep")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [p for p in input_dir.rglob("*") if p.suffix.lower() in VALID_EXTS]
    seen_hashes: set[str] = set()
    saved = 0
    skipped = 0

    for path in sorted(image_paths):
        if saved >= args.limit:
            break
        try:
            digest = file_hash(path)
            if digest in seen_hashes:
                skipped += 1
                continue
            seen_hashes.add(digest)

            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                if img.width < 300 or img.height < 300:
                    skipped += 1
                    continue
                clean_img = resize_and_pad(img, args.size)

            out_name = f"shelf_{saved:04d}.jpg"
            clean_img.save(output_dir / out_name, quality=95)
            saved += 1
        except (UnidentifiedImageError, OSError, ValueError):
            skipped += 1

    print(f"Saved clean images: {saved}")
    print(f"Skipped images: {skipped}")
    print(f"Output folder: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
