import cv2

def resize_image_aspect_ratio(img, target_size):
    """Helper to resize image while maintaining aspect ratio.

    Args:
        img (numpy.ndarray): The image to resize.
        target_size (int or tuple): If int, the larger dimension is resized to this value.
            If tuple, it represents (width, height).

    Returns:
        numpy.ndarray: The resized image.
    """
    h, w = img.shape[:2]
    if isinstance(target_size, int):
        if h > w:
            new_h, new_w = target_size, int(w * target_size / h)
        else:
            new_h, new_w = int(h * target_size / w), target_size
        final_size = (new_w, new_h)
    else:
        final_size = target_size
    return cv2.resize(img, final_size, interpolation=cv2.INTER_AREA)