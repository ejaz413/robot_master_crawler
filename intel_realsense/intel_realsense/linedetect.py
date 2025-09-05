import cv2
import numpy as np

# Load depth image
img = cv2.imread("intel_realsense/intel_realsense/lineedge_Depth.png", cv2.IMREAD_GRAYSCALE)

# Normalize to enhance contrast
norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Apply Gaussian blur to reduce noise
blur = cv2.GaussianBlur(norm, (5,5), 0)

# Edge detection
edges = cv2.Canny(blur, 50, 150, apertureSize=3)

# Detect lines using Hough transform
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=100, maxLineGap=10)

output = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) < 10:  # keep only horizontal-ish lines
            cv2.line(output, (x1,y1), (x2,y2), (0,255,0), 2)
            print(f"Detected line: ({x1},{y1}) -> ({x2},{y2}), angle={angle:.2f}")

cv2.imshow("Detected Lines", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
