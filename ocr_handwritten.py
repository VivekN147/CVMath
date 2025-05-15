import cv2
import pytesseract
import matplotlib as plt
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

gaussian_kernel = (1/16) * np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
])

sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

sharpen_kernel = np.array([
    [0, -1,  0],
    [-1, 5, -1],
    [0, -1,  0]
])
strong_sharpen = np.array([[0, -1,  0],
                           [-1, 9, -1],
                           [0, -1,  0]])

very_strong_sharpen = np.array([[-1, -1, -1],
                                [-1,  9, -1],
                                [-1, -1, -1]])




def my_imfilter(image, kernel):
    """
    Your function should meet the requirements laid out on the homework webpage.
    Apply a filter (using kernel) to an image. Return the filtered image. To
    achieve acceptable runtimes, you MUST use numpy multiplication and summation
    when applying the kernel.
    Inputs
    - image: numpy nd-array of dim (m,n) or (m, n, c)
    - kernel: numpy nd-array of dim (k, l)
    Returns
    - filtered_image: numpy nd-array of dim of equal 2D size (m,n) or 3D size (m, n, c)
    Errors if:
    - filter/kernel has any even dimension -> raise an Exception with a suitable error message.
    """
    filtered_image = np.zeros(image.shape)

    ##################
    # Your code here #
    kernel = np.flip(kernel)
    if (kernel.shape[0]%2 == 0) or (kernel.shape[1]%2 ==0):
        raise Exception("Encountered even-dimensioned kernel")
    if len(image.shape)== 2:
        h = np.copy(image)
        k = kernel.shape[0]
        l = kernel.shape[1]
        image = np.pad(image, ((((k-1)//2),((k-1)//2)),(((l-1)//2),((l-1)//2))), mode = "reflect")
        for m in range(h.shape[0]):
            for n in range(h.shape[1]):

                a = image[m:m+k,n:n+l]
                sum1 = np.sum(np.multiply(a,kernel))
                h[m,n] = sum1

    else:
        h = np.copy(image)
        for c in range(image.shape[2]):
            k = kernel.shape[0]
            l = kernel.shape[1]
            image1 = np.pad(image[:,:,c], ((((k-1)//2),((k-1)//2)),(((l-1)//2),((l-1)//2))), mode = "reflect")
            for m in range(h.shape[0]):
                for n in range(h.shape[1]):
                    a = image1[m:m+k,n:n+l]
                    sum1 = np.sum(np.multiply(a,kernel))
                    h[m,n,c] = sum1
    filtered_image = h
    


    ##################

    return filtered_image


def clean_image(img):
    """
    Loading and cleaning an image for better accuracy in OCR.
    Args:
        image_path (str): Input image path.
    Returns:
        2d array: The cleaned image.
    """
    # img = cv2.imread(image_path)
    # if img is None:
    #     raise FileNotFoundError(f"Cannot load image at {image_path}")

    img = cv2.imread(img) 
    # print(img.shape)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # plt.imshow(img, cmap='gray') 
    # plt.figure(figsize=(12, 8))
    # plt.imshow(img)
    # plt.title("OCR Result with Bounding Boxes")
    # plt.axis("off")
    # plt.show()
  
    # binarize the image 
  
# binarize the image 
    binr = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1] 
  
    # define the kernel 
    kernel = np.ones((3, 3), np.uint8) 
    
    # opening the image 
    closing = cv2.morphologyEx(binr, cv2.MORPH_CLOSE, kernel, iterations=1) 
  

    # plt.imshow(erosion, cmap='gray') 


    # plt.figure(figsize=(12, 8))
    # plt.imshow(erosion)
    # plt.title("OCR Result with Bounding Boxes")
    # plt.axis("off")
    # plt.show()
    return closing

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

# def show_image_with_boxes(image):
#     """
#     Display the image using matplotlib.
#     """
#     img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     plt.figure(figsize=(12, 8))
#     plt.imshow(img_rgb)
#     plt.title("OCR Result with Bounding Boxes")
#     plt.axis("off")
#     plt.show()



def calculate_accuracy(image_path):
    preprocessed_image = clean_image(image_path)
    boxed_img, extracted_text = ocr(preprocessed_image)
    
    print("\nExtracted Text:\n")
    print(extracted_text)

    # show_image_with_boxes(boxed_img)


def enhanced_filtering(image_path):
    # Step 1: Denoise

    # blurred = my_imfilter(image, gaussian_kernel)

    # Step 2: Enhance edges
    # edges_x = my_imfilter(blurred, sobel_x)
    # edges_y = my_imfilter(blurred, sobel_y)
    # edges = np.sqrt(edges_x**2 + edges_y**2)

    # Optional: Sharpen
    sharpened = clean_image(image_path)
    # sharpened = my_imfilter(sharpened, very_strong_sharpen)
    
    # Combine or threshold as needed
    return sharpened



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

        # img_rgb = cv2.imread(image_path1)  
        # plt.figure(figsize=(12, 8))
        # plt.imshow(img_rgb)
        # plt.title("OCR Result with Bounding Boxes")
        # plt.axis("off")
        # plt.show()
        preprocessed_image1 = enhanced_filtering(image_path1)
        boxed_img1, extracted_text1 = ocr(preprocessed_image1)
        preprocessed_image2 = enhanced_filtering(image_path2)
        boxed_img2, extracted_text2 = ocr(preprocessed_image2)
        print(extracted_text1)





        # print(extracted_text1.strip(), ground_truth1.strip())
        if extracted_text1.strip().replace(" ","") == ground_truth1.strip().replace(" ",""):
            
            accurate_count += 1
        else:
            print(extracted_text1.strip().replace(" ",""), ground_truth1.strip().replace(" ",""))

        # print(f"\nGround Truth: {ground_truth2}")
        # print(f"Extracted Text: {extracted_text2}")
        if extracted_text2.strip().replace(" ","") == ground_truth2.strip().replace(" ",""):
            accurate_count += 1
        else:
            print(extracted_text2.strip().replace(" ",""), ground_truth2.strip().replace(" ",""))
    accuracy = (accurate_count / (100 * 2)) * 100
    print(accuracy, "ocr")







