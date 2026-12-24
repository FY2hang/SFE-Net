"""Create toy inputs solely for a local pipeline check."""
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    root = Path("datasets/toy")
    root.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
        for i in range(4):
            image = Image.new("RGB", (192, 192), (40, 50 + 10 * i, 80))
            ImageDraw.Draw(image).rectangle((72, 72, 120, 120), fill="white")
            image.save(root / "images" / split / f"toy{i}.png")
            label = root / "labels" / split / f"toy{i}.txt"
            label.write_text("3 0.5 0.5 0.25 0.25\n", encoding="utf-8")


if __name__ == "__main__":
    main()
