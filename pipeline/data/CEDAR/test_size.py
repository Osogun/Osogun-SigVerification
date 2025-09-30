import os
from PIL import Image

def get_max_image_size(root_dir, extensions=(".png", ".jpg", ".jpeg")):
    max_w, max_h = 0, 0
    for subdir, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(extensions):
                img_path = os.path.join(subdir, f)
                with Image.open(img_path) as img:
                    w, h = img.size
                    max_w = max(max_w, w)
                    max_h = max(max_h, h)
    return max_w, max_h

# przykład użycia:
max_w, max_h = get_max_image_size("./test/FORGED")
print("Max width:", max_w, "Max height:", max_h)