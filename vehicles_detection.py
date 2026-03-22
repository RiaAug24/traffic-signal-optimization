from ultralytics import YOLO
import cv2
import numpy as np

def detect_objects(image_path, model_path='yolo11n.pt', conf_threshold=0.25):
    """
    Detect objects in an image using YOLOv11
    
    Args:
        image_path: Path to the input image
        model_path: Path to YOLOv11 model (default: yolo11n.pt)
                   Options: yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt
        conf_threshold: Confidence threshold for detections (default: 0.25)
    
    Returns:
        results: Detection results object
        annotated_image: Image with bounding boxes and labels
    """
    
    # Load the YOLOv11 model
    model = YOLO(model_path)
    
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Perform object detection
    results = model(image, conf=conf_threshold)
    
    # Get the annotated image with bounding boxes
    annotated_image = results[0].plot()
    
    return results, annotated_image


def print_detections(results):
    """Print detailed detection information"""
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Get confidence and class
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            class_name = result.names[cls]
            
            print(f"Detected: {class_name} | Confidence: {conf:.2f} | "
                  f"Box: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")


def main():
    # Example usage
    image_path = 'images/image1.jpg'  # Change this to your image path
    
    # Detect objects
    print("Running YOLOv11 object detection...")
    results, annotated_image = detect_objects(
        image_path=image_path,
        model_path='yolo11n.pt',  # Use nano model (fastest)
        conf_threshold=0.25
    )
    
    # Print detection results
    print("\nDetection Results:")
    print_detections(results)
    
    # Save the annotated image
    output_path = 'output_detected.jpg'
    cv2.imwrite(output_path, annotated_image)
    print(f"\nAnnotated image saved to: {output_path}")
    
    # Display the image (optional - comment out if running headless)
    cv2.imshow('YOLOv11 Detections', annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()