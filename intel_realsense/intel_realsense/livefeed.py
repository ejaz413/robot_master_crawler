import pyrealsense2 as rs
import numpy as np
import cv2

# Initialize RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

try:
    while True:
        # Get frames
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        # Convert depth to numpy
        depth_image = np.asanyarray(depth_frame.get_data())

        # Normalize to 8-bit for visualization
        norm = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Crop bottom half (where crawler floor is expected)
        roi = norm[240:480, :]

        # Reduce noise
        blur = cv2.medianBlur(roi, 5)

        # Equalize histogram to improve contrast
        equalized = cv2.equalizeHist(blur)

        # Edge detection
        edges = cv2.Canny(equalized, 30, 100)

        # Detect lines (Hough Transform)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20,
                                minLineLength=150, maxLineGap=20)

        output = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

        line_angle = None
        line_offset = None

        if lines is not None:
            # Take the longest horizontal line
            best_line = max(lines, key=lambda l: np.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1]))
            x1, y1, x2, y2 = best_line[0]

            # Compute angle (relative to horizontal)
            line_angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # Compute offset from image center
            line_center_x = int((x1 + x2) / 2)
            image_center_x = roi.shape[1] // 2
            line_offset = line_center_x - image_center_x

            # Draw detected line
            cv2.line(output, (x1,y1), (x2,y2), (0,255,0), 3)
            cv2.circle(output, (line_center_x, (y1+y2)//2), 5, (0,0,255), -1)

            # Debug print
            print(f"Angle: {line_angle:.2f} deg, Offset: {line_offset} px")

        # Show results
        cv2.imshow("Normalized ROI", roi)
        cv2.imshow("Edges", edges)
        cv2.imshow("Detected Lines", output)

        # Exit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
