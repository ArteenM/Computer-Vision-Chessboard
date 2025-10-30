import cv2
import numpy as np
import os
from detectBoard import ChessboardTracker

class PieceDetector:
    def __init__(self):
        self.empty_board = None
        self.load_empty_board()
    
    def load_empty_board(self):
        """Load empty board reference image"""
        if os.path.exists('empty_board.png'):
            self.empty_board = cv2.imread('empty_board.png')
            print("Loaded empty board reference")
            return True
        else:
            print("No empty board reference found. Run detectBoard.py first and press 's' to save empty board.")
            return False
    
    def get_square_region(self, image, row, col):
        """Extract a specific square from the board (0-indexed)"""
        size = image.shape[0]
        square_size = size // 8
        
        y1 = row * square_size
        y2 = (row + 1) * square_size
        x1 = col * square_size
        x2 = (col + 1) * square_size
        
        return image[y1:y2, x1:x2]
    
    def detect_occupancy(self, current_board, threshold=25):
        """
        Detect which squares have pieces by comparing to empty board.
        Returns 8x8 array: True = piece present, False = empty
        """
        if self.empty_board is None:
            return None
        
        occupancy = np.zeros((8, 8), dtype=bool)
        differences = np.zeros((8, 8), dtype=float)
        
        for row in range(8):
            for col in range(8):
                # Get current and empty square
                current_square = self.get_square_region(current_board, row, col)
                empty_square = self.get_square_region(self.empty_board, row, col)
                
                # Calculate difference
                diff = cv2.absdiff(current_square, empty_square)
                gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
                
                # Calculate mean difference
                mean_diff = np.mean(gray_diff)
                differences[row, col] = mean_diff
                
                # If difference is significant, a piece is present
                occupancy[row, col] = mean_diff > threshold
        
        return occupancy, differences
    
    def draw_detection_overlay(self, image, occupancy, differences=None):
        """Draw colored overlay showing detected pieces"""
        if occupancy is None:
            return image
        
        overlay = image.copy()
        size = image.shape[0]
        square_size = size // 8
        
        for row in range(8):
            for col in range(8):
                x1 = col * square_size
                y1 = row * square_size
                x2 = (col + 1) * square_size
                y2 = (row + 1) * square_size
                
                if occupancy[row, col]:
                    # Green overlay for occupied squares
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
                else:
                    # Red overlay for empty squares
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                
                # Show difference value if available
                if differences is not None:
                    text = f"{differences[row, col]:.0f}"
                    text_x = x1 + square_size // 2 - 15
                    text_y = y1 + square_size // 2 + 5
                    cv2.putText(overlay, text, (text_x, text_y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Blend with original image
        result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        
        # Draw grid lines
        for i in range(9):
            x = i * square_size
            cv2.line(result, (x, 0), (x, size), (255, 255, 255), 1)
            y = i * square_size
            cv2.line(result, (0, y), (size, y), (255, 255, 255), 1)
        
        # Add labels
        for i in range(8):
            x = i * square_size + square_size // 2 - 5
            cv2.putText(result, chr(97 + i), (x, 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y = i * square_size + square_size // 2 + 5
            cv2.putText(result, str(8 - i), (5, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        return result
    
    def board_to_text(self, occupancy):
        """Convert occupancy array to simple text representation"""
        if occupancy is None:
            return "No reference board"
        
        lines = []
        for row in range(8):
            line = ""
            for col in range(8):
                line += "X " if occupancy[row, col] else ". "
            lines.append(f"{8-row}: {line}")
        
        lines.append("   a b c d e f g h")
        return "\n".join(lines)

# Main program
if __name__ == "__main__":
    tracker = ChessboardTracker()
    detector = PieceDetector()
    cap = cv2.VideoCapture(0)

    cv2.namedWindow('Piece Detection')

    print("\nControls:")
    print("  's' - Save EMPTY board reference (make sure board is empty!)")
    print("  'd' - Toggle detection view")
    print("  't' - Adjust threshold (+/- to increase/decrease)")
    print("  'p' - Print board state to console")
    print("  'q' - Quit")
    print("\nMake sure you've run detectBoard.py first to set up corners!")

    show_detection = True
    threshold = 25

    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        if tracker.corners is None:
            cv2.putText(frame, "No board corners found! Run detectBoard.py first", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Piece Detection', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            continue
        
        # Transform board
        warped = tracker.transform_board(frame)
        
        if warped is None:
            continue
        
        # Detect pieces
        if show_detection and detector.empty_board is not None:
            occupancy, differences = detector.detect_occupancy(warped, threshold)
            detection_view = detector.draw_detection_overlay(warped, occupancy, differences)
            
            # Add status text
            status = f"Detection ON | Threshold: {threshold} | Green=Piece, Red=Empty"
            cv2.putText(detection_view, status, (10, 630), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Piece Detection', detection_view)
        else:
            status = "Detection OFF - Press 'd' to enable"
            if detector.empty_board is None:
                status = "No empty board reference - Press 's' to capture"
            cv2.putText(warped, status, (10, 630), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Piece Detection', warped)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            warped = tracker.transform_board(frame)
            if warped is not None:
                cv2.imwrite('empty_board.png', warped)
                detector.load_empty_board()
                print("Saved empty board reference!")
        elif key == ord('d'):
            show_detection = not show_detection
            print(f"Detection: {'ON' if show_detection else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            threshold += 5
            print(f"Threshold: {threshold}")
        elif key == ord('-') or key == ord('_'):
            threshold = max(5, threshold - 5)
            print(f"Threshold: {threshold}")
        elif key == ord('p'):
            if detector.empty_board is not None:
                occupancy, _ = detector.detect_occupancy(warped, threshold)
                print("\n" + detector.board_to_text(occupancy))

    cap.release()
    cv2.destroyAllWindows()