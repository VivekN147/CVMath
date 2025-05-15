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
    gray = cv2.resize(gray, (600, 200))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

    sharpened_image = cv2.filter2D(blur, -1, kernel)

    _, threshold = cv2.threshold(sharpened_image, 127, 255, cv2.THRESH_BINARY)

    # Change return to sharpened_image if using psm
    return sharpened_image

def merge_equal_signs(bounding_boxes, y_gap_thresh=20):
    """
    Merge contours that probably represent an '=' sign.
    """
    merged = []
    skip = set()

    for i in range(len(bounding_boxes)):
        if i in skip:
            continue
        x1, y1, w1, h1 = bounding_boxes[i]
        merged_flag = False
        for j in range(i + 1, len(bounding_boxes)):
            if j in skip:
                continue
            x2, y2, w2, h2 = bounding_boxes[j]

            x_aligned = abs(x1 - x2) < 5
            w_similar = abs(w1 - w2) < 10
            vertical_gap = abs(y2 - (y1 + h1))
            if x_aligned and w_similar and vertical_gap < y_gap_thresh:
                # Merging both boxes into a single box
                x_new = min(x1, x2)
                y_new = min(y1, y2)
                w_new = max(x1 + w1, x2 + w2) - x_new
                h_new = max(y1 + h1, y2 + h2) - y_new
                merged.append((x_new, y_new, w_new, h_new))
                skip.update({i, j})
                merged_flag = True
                break
        if not merged_flag:
            merged.append(bounding_boxes[i])
    return merged

def psm_10(image_path):
    image = clean_image(image_path)
    _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    merged_boxes = merge_equal_signs(bounding_boxes)
    merged_boxes.sort(key=lambda b: b[0])
    characters = []
    for x, y, w, h in merged_boxes:
        if w > 5:
            char_img = image[y:y+h, x:x+w]
            #char_img_resized = cv2.resize(char_img, (32, 48))
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

            sharpened_image = cv2.filter2D(char_img, -1, kernel)

            _, threshold = cv2.threshold(sharpened_image, 100, 255, cv2.THRESH_BINARY_INV)
            characters.append(threshold)

    final_text = ""
    for character in characters:
        _, text = ocr(character)
        text = text.rstrip()
        print(text)
        show_image_with_boxes(character)
        final_text += text

    print(final_text)
    return thresh, final_text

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
    text = pytesseract.image_to_string(img, config='--psm 7 -l eng+equ -c tessedit_char_whitelist=0123456789xy+-=')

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
        #preprocessed_image1 = clean_image(image_path1)
        #image_1, extracted_text1 = ocr(preprocessed_image1)
        image_path2 = "equation2/" + ground_truth_table.iloc[i]["File Name"] + ".png"
        ground_truth2 = ground_truth_table.iloc[i]['Equation 2']
        #preprocessed_image2 = clean_image(image_path2)
        #image_2, extracted_text2 = ocr(preprocessed_image2)
        image_1, extracted_text1 = psm_10(image_path1)
        image_2, extracted_text2 = psm_10(image_path2)

        if extracted_text1.strip().replace(" ","") == ground_truth1.strip().replace(" ",""):
            ocr_recognition_accuracy += 1
            if(extracted_text2.strip().replace(" ","") == ground_truth2.strip().replace(" ","")):
                #print(str(i) + ": both equations correctly recognized")
                both_correct_accuracy += 1
        else:
            #print(f"\nGround Truth: {ground_truth1}")
            #print(f"Extracted Text: {extracted_text1}")
            #boxed_img1 = create_bounding_boxes(image_1)
            show_image_with_boxes(image_1)

    print("OCR recognition accuracy: " + str(ocr_recognition_accuracy))
    print("Both equations correct accuracy: " + str(both_correct_accuracy))
