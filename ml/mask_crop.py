"""Common crop preprocessing for ground-truth and predicted instance masks."""
from PIL import Image


def masked_crop(image, mask):
    """Crop one instance and replace pixels outside its mask with black."""
    if image.size != mask.size:
        raise ValueError(f"Mask size {mask.size} differs from image size {image.size}.")
    mask = mask.convert("L").point(lambda value: 255 if value else 0)
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("Instance mask is empty.")
    foreground = image.convert("RGB").crop(bounds)
    return Image.composite(foreground, Image.new("RGB", foreground.size), mask.crop(bounds))
