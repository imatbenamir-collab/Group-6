import cv2

image = cv2.imread("sample_Pepper__bell__healthy.jpg")

if image is None:
    print("Error: Image not found!")
else:
    print("OpenCV successfully loaded the image!")

    height, width, channels = image.shape

    print("Image width:", width)
    print("Image height:", height)
    print("Color channels:", channels)

    cv2.imshow("Pepper Bell Healthy Leaf", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()