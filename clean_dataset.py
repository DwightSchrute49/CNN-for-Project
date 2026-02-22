import os
from PIL import Image

dataset_dir = "PetImages"

corrupted = 0

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        path = os.path.join(root, file)
        try:
            img = Image.open(path)
            img.verify()
        except:
            print("Removing corrupted file:", path)
            os.remove(path)
            corrupted += 1

print("Done. Removed", corrupted, "corrupted images.")