"""
Object Detection Alternatives to YOLO - Implementation Guide

This file contains implementations for several high-performing object detection models.
Each has different strengths depending on your use case.
"""

# ============================================================================
# 1. RT-DETR (Real-Time Detection Transformer) - Best accuracy/speed balance
# ============================================================================
"""
RT-DETR by Baidu - Excellent accuracy with real-time performance
Pros: State-of-the-art accuracy, good speed, transformer-based
"""

from ultralytics import RTDETR
import cv2

def detect_with_rtdetr(image_path, model_size='l'):
    """
    RT-DETR Detection - Often outperforms YOLO in accuracy
    
    Args:
        image_path: Path to image
        model_size: 'l' (large) or 'x' (extra-large)
    """
    model = RTDETR(f'rtdetr-{model_size}.pt')
    results = model(image_path)
    annotated = results[0].plot()
    cv2.imwrite('rtdetr_output.jpg', annotated)
    return results


# ============================================================================
# 2. Facebook's Detectron2 - Best for research and fine-tuning
# ============================================================================
"""
Detectron2 by Meta AI - Industry standard, highly flexible
Pros: Excellent accuracy, many pre-trained models, highly customizable
Install: pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
"""

def detect_with_detectron2(image_path):
    """
    Detectron2 with Faster R-CNN - Very high accuracy
    """
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    from detectron2.utils.visualizer import Visualizer
    from detectron2.data import MetadataCatalog
    import cv2
    
    # Setup config
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    )
    
    # Create predictor
    predictor = DefaultPredictor(cfg)
    
    # Run detection
    img = cv2.imread(image_path)
    outputs = predictor(img)
    
    # Visualize
    v = Visualizer(img[:, :, ::-1], MetadataCatalog.get(cfg.DATASETS.TRAIN[0]), scale=1.2)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    cv2.imwrite('detectron2_output.jpg', out.get_image()[:, :, ::-1])
    
    return outputs


# ============================================================================
# 3. Microsoft's Florence-2 - Best for zero-shot and visual understanding
# ============================================================================
"""
Florence-2 by Microsoft - Vision foundation model with detection capabilities
Pros: Can detect objects with natural language prompts, no training needed
Install: pip install transformers pillow torch
"""

def detect_with_florence2(image_path, prompt="<OD>"):
    """
    Florence-2 - Can detect objects AND answer visual questions
    
    Prompts:
        "<OD>" - Standard object detection
        "<DENSE_REGION_CAPTION>" - Detailed region descriptions
        "<REGION_PROPOSAL>" - Propose regions of interest
    """
    from transformers import AutoProcessor, AutoModelForCausalLM
    from PIL import Image, ImageDraw
    
    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Florence-2-large", trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(
        "microsoft/Florence-2-large", trust_remote_code=True
    )
    
    image = Image.open(image_path)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    
    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=1024,
        num_beams=3
    )
    
    result = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(result, task=prompt, image_size=(image.width, image.height))
    
    # Draw results
    draw = ImageDraw.Draw(image)
    for bbox, label in zip(parsed['<OD>']['bboxes'], parsed['<OD>']['labels']):
        draw.rectangle(bbox, outline="red", width=3)
        draw.text((bbox[0], bbox[1]), label, fill="red")
    
    image.save('florence2_output.jpg')
    return parsed


# ============================================================================
# 4. Google's EfficientDet - Best for mobile/edge deployment
# ============================================================================
"""
EfficientDet - Optimized for efficiency
Pros: Excellent for mobile devices, low memory footprint
Install: pip install tensorflow tensorflow-hub
"""

def detect_with_efficientdet(image_path):
    """
    EfficientDet - Great for resource-constrained environments
    """
    import tensorflow as tf
    import tensorflow_hub as hub
    import numpy as np
    from PIL import Image, ImageDraw
    
    # Load model
    model = hub.load("https://tfhub.dev/tensorflow/efficientdet/d0/1")
    
    # Load and preprocess image
    img = Image.open(image_path)
    img_array = np.array(img)
    input_tensor = tf.convert_to_tensor(img_array)
    input_tensor = input_tensor[tf.newaxis, ...]
    
    # Run detection
    detections = model(input_tensor)
    
    # Process results
    num_detections = int(detections['num_detections'][0])
    boxes = detections['detection_boxes'][0].numpy()[:num_detections]
    scores = detections['detection_scores'][0].numpy()[:num_detections]
    classes = detections['detection_classes'][0].numpy()[:num_detections]
    
    # Draw boxes
    draw = ImageDraw.Draw(img)
    h, w = img.height, img.width
    for box, score in zip(boxes, scores):
        if score > 0.5:
            ymin, xmin, ymax, xmax = box
            coords = [xmin*w, ymin*h, xmax*w, ymax*h]
            draw.rectangle(coords, outline="green", width=3)
    
    img.save('efficientdet_output.jpg')
    return detections


# ============================================================================
# 5. Grounding DINO - Best for open-vocabulary detection
# ============================================================================
"""
Grounding DINO - Detect ANY object using text descriptions
Pros: No predefined classes, detect anything with natural language
Install: pip install groundingdino-py
"""

def detect_with_grounding_dino(image_path, text_prompt="person . car . dog . cat"):
    """
    Grounding DINO - Detect objects using natural language descriptions
    
    Args:
        text_prompt: Text describing objects to detect (separate with ' . ')
    """
    from groundingdino.util.inference import load_model, predict
    from PIL import Image
    
    model = load_model(
        "groundingdino/config/GroundingDINO_SwinT_OGC.py",
        "weights/groundingdino_swint_ogc.pth"
    )
    
    image = Image.open(image_path)
    boxes, logits, phrases = predict(
        model=model,
        image=image,
        caption=text_prompt,
        box_threshold=0.35,
        text_threshold=0.25
    )
    
    # Visualize (implementation simplified)
    print(f"Detected: {phrases}")
    print(f"Confidence scores: {logits}")
    return boxes, phrases


# ============================================================================
# 6. MMDetection - Best for state-of-the-art research models
# ============================================================================
"""
MMDetection by OpenMMLab - Access to 300+ detection models
Pros: Cutting-edge models, excellent documentation
Install: pip install mmdet mmcv
"""

def detect_with_mmdetection(image_path):
    """
    MMDetection - Access to latest research models
    """
    from mmdet.apis import init_detector, inference_detector
    import mmcv
    
    config_file = 'configs/faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py'
    checkpoint_file = 'checkpoints/faster_rcnn_r50_fpn_1x_coco.pth'
    
    model = init_detector(config_file, checkpoint_file, device='cuda:0')
    result = inference_detector(model, image_path)
    
    # Visualize
    model.show_result(image_path, result, out_file='mmdet_output.jpg')
    return result


# ============================================================================
# COMPARISON & RECOMMENDATIONS
# ============================================================================
"""
QUICK COMPARISON:

1. RT-DETR (Ultralytics)
   - Speed: ⭐⭐⭐⭐⭐
   - Accuracy: ⭐⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐⭐⭐
   - Best for: General purpose, often better than YOLO

2. Detectron2 (Meta)
   - Speed: ⭐⭐⭐
   - Accuracy: ⭐⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐⭐
   - Best for: Research, fine-tuning, custom datasets

3. Florence-2 (Microsoft)
   - Speed: ⭐⭐⭐
   - Accuracy: ⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐⭐⭐
   - Best for: Zero-shot detection, visual Q&A

4. EfficientDet (Google)
   - Speed: ⭐⭐⭐⭐
   - Accuracy: ⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐⭐
   - Best for: Mobile/edge devices, low resources

5. Grounding DINO
   - Speed: ⭐⭐⭐
   - Accuracy: ⭐⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐
   - Best for: Open-vocabulary, custom objects without training

6. MMDetection
   - Speed: ⭐⭐⭐⭐ (varies)
   - Accuracy: ⭐⭐⭐⭐⭐
   - Ease of Use: ⭐⭐⭐
   - Best for: Research, latest SOTA models

MY TOP RECOMMENDATIONS:
1. Start with RT-DETR - Often beats YOLO with same ease of use
2. Use Detectron2 for serious projects requiring customization
3. Try Florence-2 if you need flexibility in what to detect
4. Use Grounding DINO for detecting objects not in COCO dataset
"""


# Example usage
if __name__ == "__main__":
    image_path = "images/traffic.jpg"
    
    # Try RT-DETR (easiest alternative)
    print("Running RT-DETR...")
    results = detect_with_rtdetr(image_path)
    print("Done! Check rtdetr_output.jpg")