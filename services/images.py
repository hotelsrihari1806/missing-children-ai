import io
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED = {"jpg", "jpeg", "png", "webp"}


class ImageError(ValueError):
    pass


def load_upload(file_storage, max_side=900):
    """Validate an uploaded photo. Returns (bgr_array, jpeg_bytes).

    Re-encoding to JPEG also strips EXIF/GPS metadata, which is a privacy win."""
    if not file_storage or not file_storage.filename:
        raise ImageError("No file selected.")
    ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
    if ext not in ALLOWED:
        raise ImageError("Use a JPG, PNG or WEBP photo.")
    try:
        img = Image.open(file_storage.stream)
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise ImageError("That file is not a readable image.")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88, optimize=True)
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return bgr, buf.getvalue()


def thumb_data_uri(jpeg_bytes, side=320):
    import base64
    img = Image.open(io.BytesIO(jpeg_bytes))
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
