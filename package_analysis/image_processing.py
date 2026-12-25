import cv2


def preprocess_image(image_path):
    """
    Load and preprocess a packaging image.

    Returns:
        A grayscale, contrast-enhanced image.
    """

    # Load the image
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    # Resize the image if it is too small
    height, width = image.shape[:2]

    if width < 1200:
        scale = 1200 / width

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    # Convert to grayscale
    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Improve local contrast using CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(grayscale)

    return enhanced
