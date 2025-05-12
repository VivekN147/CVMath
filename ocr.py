import cv2
import pytesseract
import matplotlib as plt
import pandas as pd
import matplotlib.pyplot as plt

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
    # data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    # n_boxes = len(data['level'])
    # for i in range(n_boxes):
    #     if int(data['conf'][i]) > 50:
    #         (x, y, w, h) = (data['left'][i], data['top'][i],
    #                        data['width'][i], data['height'][i])
    #         cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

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

    accurate_count = 0
    total_count = len(ground_truth_table)
    for i in range(100):
        print(i)
        image_path1 = "equation1/" + ground_truth_table.iloc[i]["File Name"] + ".png"
        ground_truth1 = ground_truth_table.iloc[i]['Equation 1']
        image_path2 = "equation2/" + ground_truth_table.iloc[i]["File Name"] + ".png"
        ground_truth2 = ground_truth_table.loc[i]['Equation 2']
        preprocessed_image1 = clean_image(image_path1)
        boxed_img1, extracted_text1 = ocr(preprocessed_image1)
        preprocessed_image2 = clean_image(image_path2)
        boxed_img2, extracted_text2 = ocr(preprocessed_image2)



        print(f"\nGround Truth: {ground_truth1}")
        print(f"Extracted Text: {extracted_text1}")

        # print(extracted_text1.strip(), ground_truth1.strip())
        if extracted_text1.strip().replace(" ","") == ground_truth1.strip().replace(" ",""):
            
            accurate_count += 1

        # print(f"\nGround Truth: {ground_truth2}")
        # print(f"Extracted Text: {extracted_text2}")
        if extracted_text2.strip().replace(" ","") == ground_truth2.strip().replace(" ",""):
            accurate_count += 1
    accuracy = (accurate_count / (total_count * 2)) * 100
    print(accuracy)





