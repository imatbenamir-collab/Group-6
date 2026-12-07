
import cv2
import numpy as np

# 1. Load image
image = cv2.imread("sample_Potato___Late_blight.jpg")

if image is None:
    print("Image not found!")
    exit()

# 2. Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 3. Detect green areas
lower_green = np.array([25, 30, 30])
upper_green = np.array([100, 255, 255])

mask = cv2.inRange(hsv, lower_green, upper_green)

# 4. Clean mask
kernel = np.ones((5, 5), np.uint8)

mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# 5. Find contours
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    print("No leaf detected!")
    exit()

# 6. Get largest contour
leaf = max(contours, key=cv2.contourArea)

# 7. Calculate area and perimeter
area = cv2.contourArea(leaf)
perimeter = cv2.arcLength(leaf, True)

# 8. Calculate rotated rectangle
rect = cv2.minAreaRect(leaf)

(center_x, center_y), (width, height), angle = rect

leaf_length = max(width, height)
leaf_width = min(width, height)

# 9. Calculate aspect ratio
aspect_ratio = (
    leaf_length / leaf_width
    if leaf_width > 0 else 0
)

# 10. Display measurements
print("\n========== LEAF MEASUREMENTS ==========")
print("Area:", round(area, 2), "pixels²")
print("Perimeter:", round(perimeter, 2), "pixels")
print("Length:", round(leaf_length, 2), "pixels")
print("Width:", round(leaf_width, 2), "pixels")
print("Aspect Ratio:", round(aspect_ratio, 3))

# 11. Draw contour and rotated rectangle
result = image.copy()

cv2.drawContours(result, [leaf], -1, (0, 0, 255), 2)

box = cv2.boxPoints(rect)
box = np.int32(box)

cv2.drawContours(result, [box], 0, (255, 0, 0), 2)

# 12. Display images
cv2.imshow("Original Leaf", image)
cv2.imshow("Leaf Mask", mask)
cv2.imshow("Detected Leaf", result)

cv2.waitKey(0)
cv2.destroyAllWindows()
