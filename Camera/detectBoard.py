import cv2
import numpy as np
import json
import os

class ChessboardTracker:
    def __init__(self):
        self.corners = None
        self.selecting = False
        self.temp_corners = []
        self.config_file = 'board_config.json'
        
        # Try to load saved corners
        self.load_corners()
    
    def save_corners(self):
        """Save corners to file"""
        if self.corners is not None:
            with open(self.config_file, 'w') as f:
                json.dump(self.corners.tolist(), f)
            print("Board corners saved!")
    
    def load_corners(self):
        """Load corners from file"""
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                self.corners = np.array(json.load(f), dtype=np.float32)
            print("Loaded saved board corners")
            return True
        return False
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks for corner selection"""
        if event == cv2.EVENT_LBUTTONDOWN and self.selecting:
            self.temp_corners.append([x, y])
            print(f"Corner {len(self.temp_corners)} selected: ({x}, {y})")
            
            if len(self.temp_corners) == 4:
                self.corners = np.array(self.temp_corners, dtype=np.float32)
                self.temp_corners = []
                self.selecting = False
                self.save_corners()
                print("All corners selected! Board locked in.")
    
    def transform_board(self, frame):
        """Apply perspective transform to get top-down view"""
        if self.corners is None:
            return None
        
        size = 640
        
        # Destination points (perfect square)
        dst = np.array([
            [0, 0],
            [size, 0],
            [size, size],
            [0, size]
        ], dtype=np.float32)
        
        # Get transformation matrix
        matrix = cv2.getPerspectiveTransform(self.corners, dst)
        
        # Apply transformation
        warped = cv2.warpPerspective(frame, matrix, (size, size))
        
        return warped

def draw_grid(image):
    """Draw 8x8 grid on the board"""
    size = image.shape[0]
    square_size = size // 8
    
    overlay = image.copy()
    
    # Draw vertical lines
    for i in range(9):
        x = i * square_size
        cv2.line(overlay, (x, 0), (x, size), (0, 255, 0), 2)
    
    # Draw horizontal lines
    for i in range(9):
        y = i * square_size
        cv2.line(overlay, (0, y), (size, y), (0, 255, 0), 2)
    
    # Add labels (a-h, 1-8)
    for i in range(8):
        # Column labels (a-h)
        x = i * square_size + square_size // 2 - 10
        cv2.putText(overlay, chr(97 + i), (x, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Row labels (8-1, chess notation)
        y = i * square_size + square_size // 2 + 10
        cv2.putText(overlay, str(8 - i), (10, y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    return overlay

# Only run this if the file is executed directly
if __name__ == "__main__":
    # Main program
    tracker = ChessboardTracker()
    cap = cv2.VideoCapture(0)

    cv2.namedWindow('Chess Board Tracker')
    cv2.setMouseCallback('Chess Board Tracker', tracker.mouse_callback)

    print("\nControls:")
    print("  'c' - Start corner selection (click 4 corners: top-left, top-right, bottom-right, bottom-left)")
    print("  'r' - Reset corners")
    print("  's' - Save reference image of empty board")
    print("  'q' - Quit")

    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        display_frame = frame.copy()
        
        # Draw temporary corners during selection
        if tracker.selecting:
            for i, corner in enumerate(tracker.temp_corners):
                cv2.circle(display_frame, tuple(corner), 8, (0, 255, 0), -1)
                cv2.putText(display_frame, str(i+1), (corner[0]+15, corner[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(display_frame, f"Click corner {len(tracker.temp_corners)+1} of 4", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # If corners are set, show the transformed board
        if tracker.corners is not None:
            # Draw corners on original view
            for i, corner in enumerate(tracker.corners):
                cv2.circle(display_frame, tuple(corner.astype(int)), 8, (0, 255, 0), -1)
            
            # Draw board outline
            cv2.polylines(display_frame, [tracker.corners.astype(int)], True, (0, 255, 0), 3)
            
            # Transform and show board view
            warped = tracker.transform_board(frame)
            if warped is not None:
                grid_image = draw_grid(warped)
                cv2.imshow('Board View with Grid', grid_image)
            
            cv2.putText(display_frame, "Board Locked - Press 's' to save", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display_frame, "Press 'c' to select board corners", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow('Chess Board Tracker', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            tracker.selecting = True
            tracker.temp_corners = []
            print("\nClick the 4 corners in order: top-left, top-right, bottom-right, bottom-left")
        elif key == ord('r'):
            tracker.corners = None
            tracker.temp_corners = []
            tracker.selecting = False
            if os.path.exists(tracker.config_file):
                os.remove(tracker.config_file)
            print("Corners reset")
        elif key == ord('s') and tracker.corners is not None:
            warped = tracker.transform_board(frame)
            if warped is not None:
                cv2.imwrite('empty_board.png', warped)
                print("Saved reference image: empty_board.png")

    cap.release()
    cv2.destroyAllWindows()