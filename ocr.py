import cv2
import pytesseract
import matplotlib as plt
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random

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
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

    sharpened_image = cv2.filter2D(blur, -1, kernel)

    #_, threshold = cv2.threshold(sharpened_image, 127, 255, cv2.THRESH_BINARY)
    
    return sharpened_image

def filter_extracted_text(extracted_text):
    # OCR was regularly misclassifying these cases, we are just manually replacing them since they're so common
    # Finetuning the pytesseract OCR may have been possible but unrealistic in the time frame given
    filtered_extracted_text = extracted_text.replace("S", "5")
    filtered_extracted_text = filtered_extracted_text.replace("T", "1")
    filtered_extracted_text = filtered_extracted_text.replace("B", "13")
    return filtered_extracted_text

def ocr(img):
    """
    Performs OCR on the given image file.
    Args:
        img (2d array): Input image.
    Returns:
        str: The extracted text from the image.
    """

    # Change path to whatever is locally set up for you
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    text = pytesseract.image_to_string(img, config='--oem 3 --psm 6 -l eng+equ')

    return img, text

def create_bounding_boxes(image):
    # Adding bounding boxes to visualize OCR locations
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    n_boxes = len(data['level'])
    for i in range(n_boxes):
        if int(data['conf'][i]) > 50:
            (x, y, w, h) = (data['left'][i], data['top'][i],
                           data['width'][i], data['height'][i])
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return image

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



def calculate_accuracy(image_path):
    preprocessed_image = clean_image(image_path)
    boxed_img, extracted_text = ocr(preprocessed_image)
    
    print("\nExtracted Text:\n")
    print(extracted_text)

    show_image_with_boxes(boxed_img)


if __name__ == "__main__":
    # images named as IMG_000000.jpg, IMG_00001.jpg, etc.
    images1 = [(f"equation1/IMG_{str(i).zfill(5)}.png", "IMG_"+str(i).zfill(5)) for i in range(1, 101)]
    images2 = [(f"equation2/IMG_{str(i).zfill(5)}.png", "IMG_"+str(i).zfill(5)) for i in range(1, 101)]

    ground_truth_csv = "Equation_db.csv"
    ground_truth_table = pd.read_csv(ground_truth_csv)

    ocr_recognition_accuracy = 0
    both_correct_accuracy = 0

    sample = random.sample(range(len(ground_truth_table)), 100)
    for i in range(100):
        image_path1 = "equation1/" + ground_truth_table.iloc[i]["File Name"] + ".png"
        ground_truth1 = ground_truth_table.iloc[i]['Equation 1']
        preprocessed_image1 = clean_image(image_path1)
        image_1, extracted_text1 = ocr(preprocessed_image1)
        image_path2 = "equation2/" + ground_truth_table.iloc[i]["File Name"] + ".png"
        ground_truth2 = ground_truth_table.iloc[i]['Equation 2']
        preprocessed_image2 = clean_image(image_path2)
        image_2, extracted_text2 = ocr(preprocessed_image2)

        extracted_text1 = filter_extracted_text(extracted_text1)
        extracted_text2 = filter_extracted_text(extracted_text2)

        if extracted_text1.strip().replace(" ","") == ground_truth1.strip().replace(" ",""):
            ocr_recognition_accuracy += 1
            if(extracted_text2.strip().replace(" ","") == ground_truth2.strip().replace(" ","")):
                #print(str(i) + ": both equations correctly recognized")
                both_correct_accuracy += 1
        else:
            print(f"\nGround Truth: {ground_truth1}")
            print(f"Extracted Text: {extracted_text1}")
            #boxed_img1 = create_bounding_boxes(image_1)
            #show_image_with_boxes(image_1)

    print("OCR recognition accuracy: " + str(ocr_recognition_accuracy))
    print("Both equations correct accuracy: " + str(both_correct_accuracy))
