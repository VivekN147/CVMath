import cv2
import pytesseract
import matplotlib as plt

def clean_image(image_path):
    """
    Loading and cleaning an image for better accuracy in OCR.
    Args:
        image_path (str): Input image path.
    Returns:
        2d array: The cleaned image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image at {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # We probably don't need to clear noise but including it in case
    # If including blur, make sure to change the input image for thresholding
    # blur = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    return threshold

def ocr(img):
    """
    Performs OCR on the given image file.
    Args:
        img (2d array): Input image.
    Returns:
        str: The extracted text from the image.
    """

    # Adding bounding boxes to visualize OCR locations
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    n_boxes = len(data['level'])
    for i in range(n_boxes):
        if int(data['conf'][i]) > 50:
            (x, y, w, h) = (data['left'][i], data['top'][i],
                           data['width'][i], data['height'][i])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    text = pytesseract.image_to_string(img)
    return img, text

def show_image_with_boxes(image):
    """
    Display the image using matplotlib.
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(img_rgb)
    plt.title("OCR Result with Bounding Boxes")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    image_path = input("Enter the path to the image file: ")

    preprocessed_image = clean_image(image_path)
    boxed_img, extracted_text = ocr(preprocessed_image)
    
    print("\nExtracted Text:\n")
    print(extracted_text)

    show_image_with_boxes(boxed_img)