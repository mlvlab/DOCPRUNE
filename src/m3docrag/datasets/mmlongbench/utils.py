# extract_images is adapted from MMLongBench-Doc run_lvlm.py
# (https://github.com/mayubo2333/MMLongBench-Doc, Apache-2.0), with modifications.
import os
import re
import fitz
from PIL import Image
Image.MAX_IMAGE_PIXELS = None


def extract_images(sample, document_path, max_pages=1000, resolution=144):
    image_list = list()
    os.makedirs("./tmp", exist_ok=True)
    doc_name = re.sub(r"\.pdf$", "", sample["doc_id"]).split("/")[-1]
    with fitz.open(os.path.join(document_path, sample["doc_id"])) as pdf:
        for index, page in enumerate(pdf[:max_pages]):
            if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                im = page.get_pixmap(dpi=resolution)
                im.save(f"./tmp/{doc_name}_{index+1}.png")
            image_list.append(f"./tmp/{doc_name}_{index+1}.png")

    return image_list
