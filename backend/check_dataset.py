from pathlib import Path
from PIL import Image

dataset_path = Path("dataset")

categories = ["good", "surface_crack", "missing_pin"]

for category in categories:
    folder = dataset_path / category

    print(f"\nChecking {category}:")

    for file in sorted(folder.iterdir()):
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".jfif"]:
            try:
                with Image.open(file) as img:
                    img.verify()

                print(f"Valid: {file.name}")

            except Exception as e:
                print(f"Invalid: {file.name} - {e}")