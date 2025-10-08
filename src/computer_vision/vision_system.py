#!/usr/bin/env python3
"""
Computer Vision System for Charging Pad Detection and Tracking
Author: Sumit Bahl (2022eeb1217)
Description: Advanced computer vision algorithms for precise landing target detection
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
import logging
from dataclasses import dataclass
import time

logger = logging.getLogger(__name__)

@dataclass
class DetectionResult:
    """Result of charging pad detection"""
    center: Tuple[int, int]      # Center coordinates in pixels
    corners: np.ndarray          # Corner points of the detection
    area: float                  # Area of detected region
    confidence: float            # Detection confidence (0-1)
    distance_estimate: float     # Estimated distance in meters
    orientation: float           # Pad orientation in degrees
    timestamp: float            # Detection timestamp

@dataclass
class CameraCalibration:
    """Camera calibration parameters"""
    intrinsic_matrix: np.ndarray    # Camera intrinsic matrix
    distortion_coeffs: np.ndarray   # Distortion coefficients
    image_size: Tuple[int, int]     # Image dimensions (width, height)
    focal_length: float            # Focal length in pixels
    
class ArUcoDetector:
    """ArUco marker-based charging pad detection"""
    
    def __init__(self, marker_size: float = 0.1, dictionary_type=cv2.aruco.DICT_6X6_250):
        self.marker_size = marker_size  # Physical size of marker in meters
        self.dictionary = cv2.aruco.Dictionary_get(dictionary_type)
        self.parameters = cv2.aruco.DetectorParameters_create()
        
        # Optimize detector parameters
        self.parameters.adaptiveThreshWinSizeMin = 3
        self.parameters.adaptiveThreshWinSizeMax = 23
        self.parameters.adaptiveThreshWinSizeStep = 10
        self.parameters.adaptiveThreshConstant = 7
        self.parameters.minMarkerPerimeterRate = 0.03
        self.parameters.maxMarkerPerimeterRate = 4.0
        self.parameters.polygonalApproxAccuracyRate = 0.03
        self.parameters.minCornerDistanceRate = 0.05
        self.parameters.minDistanceToBorder = 3
        self.parameters.markerBorderBits = 1
        self.parameters.perspectiveRemovePixelPerCell = 4
        self.parameters.perspectiveRemoveIgnoredMarginPerCell = 0.13
        
    def detect_markers(self, image: np.ndarray, 
                      camera_matrix: np.ndarray,
                      distortion_coeffs: np.ndarray) -> List[DetectionResult]:
        """Detect ArUco markers in image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect markers
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, self.dictionary, parameters=self.parameters)
        
        results = []
        if ids is not None:
            # Estimate pose of each marker
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, self.marker_size, camera_matrix, distortion_coeffs)
            
            for i, (corner, rvec, tvec) in enumerate(zip(corners, rvecs, tvecs)):
                # Calculate center
                center = np.mean(corner[0], axis=0).astype(int)
                
                # Calculate area
                area = cv2.contourArea(corner[0])
                
                # Estimate distance from translation vector
                distance = np.linalg.norm(tvec[0])
                
                # Calculate orientation from rotation vector
                rotation_matrix, _ = cv2.Rodrigues(rvec[0])
                orientation = np.degrees(np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
                
                # Calculate confidence based on detection quality
                confidence = self.calculate_marker_confidence(corner[0], gray)
                
                result = DetectionResult(
                    center=(center[0], center[1]),
                    corners=corner[0],
                    area=area,
                    confidence=confidence,
                    distance_estimate=distance,
                    orientation=orientation,
                    timestamp=time.time()
                )
                
                results.append(result)
                
        return results
        
    def calculate_marker_confidence(self, corners: np.ndarray, gray_image: np.ndarray) -> float:
        """Calculate confidence score for marker detection"""
        # Create mask for marker region
        mask = np.zeros(gray_image.shape, dtype=np.uint8)
        cv2.fillPoly(mask, [corners.astype(int)], 255)
        
        # Calculate contrast within marker region
        roi = cv2.bitwise_and(gray_image, mask)
        mean_intensity = cv2.mean(gray_image, mask)[0]
        
        # Calculate edge strength
        edges = cv2.Canny(roi, 50, 150)
        edge_density = np.count_nonzero(edges) / np.count_nonzero(mask)
        
        # Combine metrics for confidence
        contrast_score = min(1.0, mean_intensity / 128.0)
        edge_score = min(1.0, edge_density * 10)
        
        confidence = (contrast_score + edge_score) / 2.0
        return confidence

class YOLODetector:
    """YOLO-based object detection for charging pads"""
    
    def __init__(self, weights_path: str, config_path: str, classes_path: str):
        self.net = None
        self.classes = []
        self.output_layers = []
        self.colors = []
        
        try:
            # Load YOLO network
            self.net = cv2.dnn.readNet(weights_path, config_path)
            
            # Load class names
            with open(classes_path, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
                
            # Get output layer names
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
            
            # Generate colors for each class
            self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
            
            logger.info(f"YOLO detector initialized with {len(self.classes)} classes")
            
        except Exception as e:
            logger.error(f"Failed to initialize YOLO detector: {e}")
            
    def detect_objects(self, image: np.ndarray, confidence_threshold: float = 0.5,
                      nms_threshold: float = 0.4) -> List[DetectionResult]:
        """Detect objects using YOLO"""
        if self.net is None:
            return []
            
        height, width, channels = image.shape
        
        # Prepare input blob
        blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        
        # Run forward pass
        outputs = self.net.forward(self.output_layers)
        
        # Parse detections
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > confidence_threshold:
                    # Object detected
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
                    
        # Apply non-maximum suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)
        
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                
                # Create corners array
                corners = np.array([
                    [x, y], [x + w, y], [x + w, y + h], [x, y + h]
                ])
                
                # Estimate distance based on bounding box size
                reference_size = 50  # pixels at 1 meter
                distance_estimate = reference_size / max(w, h)
                
                result = DetectionResult(
                    center=(x + w // 2, y + h // 2),
                    corners=corners,
                    area=w * h,
                    confidence=confidences[i],
                    distance_estimate=distance_estimate,
                    orientation=0.0,  # Cannot determine orientation from bounding box
                    timestamp=time.time()
                )
                
                results.append(result)
                
        return results

class TemplateDetector:
    """Template matching-based detection"""
    
    def __init__(self, template_path: str):
        self.template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            logger.error(f"Failed to load template from {template_path}")
        self.template_height, self.template_width = self.template.shape
        
    def detect_template(self, image: np.ndarray, 
                       threshold: float = 0.8) -> List[DetectionResult]:
        """Detect charging pad using template matching"""
        if self.template is None:
            return []
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Multi-scale template matching
        results = []
        scales = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
        
        for scale in scales:
            # Resize template
            scaled_template = cv2.resize(self.template, None, fx=scale, fy=scale)
            
            if scaled_template.shape[0] > gray.shape[0] or scaled_template.shape[1] > gray.shape[1]:
                continue
                
            # Template matching
            result_map = cv2.matchTemplate(gray, scaled_template, cv2.TM_CCOEFF_NORMED)
            locations = np.where(result_map >= threshold)
            
            for y, x in zip(*locations):
                confidence = result_map[y, x]
                
                # Calculate corners
                h, w = scaled_template.shape
                corners = np.array([
                    [x, y], [x + w, y], [x + w, y + h], [x, y + h]
                ])
                
                # Estimate distance based on scale
                distance_estimate = 1.0 / scale  # Simplified distance estimation
                
                detection = DetectionResult(
                    center=(x + w // 2, y + h // 2),
                    corners=corners,
                    area=w * h,
                    confidence=confidence,
                    distance_estimate=distance_estimate,
                    orientation=0.0,
                    timestamp=time.time()
                )
                
                results.append(detection)
                
        # Remove overlapping detections
        results = self.non_maximum_suppression(results, overlap_threshold=0.3)
        
        return results
        
    def non_maximum_suppression(self, detections: List[DetectionResult], 
                               overlap_threshold: float = 0.3) -> List[DetectionResult]:
        """Remove overlapping detections"""
        if len(detections) == 0:
            return []
            
        # Sort by confidence
        detections.sort(key=lambda x: x.confidence, reverse=True)
        
        keep = []
        for detection in detections:
            overlap = False
            for kept_detection in keep:
                if self.calculate_overlap(detection, kept_detection) > overlap_threshold:
                    overlap = True
                    break
                    
            if not overlap:
                keep.append(detection)
                
        return keep
        
    def calculate_overlap(self, det1: DetectionResult, det2: DetectionResult) -> float:
        """Calculate overlap between two detections"""
        # Calculate bounding rectangles
        x1_min, y1_min = np.min(det1.corners, axis=0)
        x1_max, y1_max = np.max(det1.corners, axis=0)
        
        x2_min, y2_min = np.min(det2.corners, axis=0)
        x2_max, y2_max = np.max(det2.corners, axis=0)
        
        # Calculate intersection
        x_left = max(x1_min, x2_min)
        y_top = max(y1_min, y2_min)
        x_right = min(x1_max, x2_max)
        y_bottom = min(y1_max, y2_max)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
            
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = area1 + area2 - intersection_area
        
        return intersection_area / union_area if union_area > 0 else 0.0

class OpticalFlowTracker:
    """Optical flow-based tracking for velocity estimation"""
    
    def __init__(self):
        # Lucas-Kanade parameters
        self.lk_params = dict(winSize=(15, 15),
                             maxLevel=2,
                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        self.prev_gray = None
        self.prev_points = None
        self.tracks = []
        self.track_len = 10
        
    def update(self, image: np.ndarray, detection: Optional[DetectionResult] = None) -> np.ndarray:
        """Update optical flow tracking"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return np.array([0.0, 0.0])
            
        # Track existing points
        if len(self.tracks) > 0:
            img0, img1 = self.prev_gray, gray
            p0 = np.float32([tr[-1] for tr in self.tracks]).reshape(-1, 1, 2)
            p1, status, error = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **self.lk_params)
            
            # Keep good tracks
            good_new = p1[status == 1]
            good_old = p0[status == 1]
            
            # Update tracks
            for i, (tr, (x, y)) in enumerate(zip(self.tracks, p1.reshape(-1, 2))):
                if status[i] == 1:
                    tr.append((x, y))
                    if len(tr) > self.track_len:
                        del tr[0]
                        
            self.tracks = [tr for tr, st in zip(self.tracks, status) if st == 1]
            
        # Add new points if detection is available
        if detection is not None and len(self.tracks) < 100:
            # Use corners of detection as feature points
            for corner in detection.corners:
                self.tracks.append([tuple(corner)])
                
        # Calculate average velocity
        if len(self.tracks) > 0:
            velocities = []
            for track in self.tracks:
                if len(track) >= 2:
                    dx = track[-1][0] - track[-2][0]
                    dy = track[-1][1] - track[-2][1]
                    velocities.append([dx, dy])
                    
            if velocities:
                avg_velocity = np.mean(velocities, axis=0)
            else:
                avg_velocity = np.array([0.0, 0.0])
        else:
            avg_velocity = np.array([0.0, 0.0])
            
        self.prev_gray = gray
        return avg_velocity

class VisionSystem:
    """Main computer vision system integrating multiple detection methods"""
    
    def __init__(self, camera_calibration: CameraCalibration):
        self.camera_calibration = camera_calibration
        
        # Initialize detectors
        self.aruco_detector = ArUcoDetector()
        self.yolo_detector = None  # Initialize if weights are available
        self.template_detector = None  # Initialize if template is available
        self.optical_flow_tracker = OpticalFlowTracker()
        
        # Detection fusion parameters
        self.detection_history = []
        self.max_history_length = 10
        
        # Kalman filter for smooth tracking
        self.kalman_filter = self.initialize_kalman_filter()
        
    def initialize_kalman_filter(self) -> cv2.KalmanFilter:
        """Initialize Kalman filter for position tracking"""
        kf = cv2.KalmanFilter(4, 2)  # 4 state variables, 2 measurements
        
        # State transition matrix (position and velocity)
        dt = 1.0 / 30.0  # Assuming 30 FPS
        kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise covariance
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        
        # Measurement noise covariance
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 10
        
        # Error covariance
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
        
        return kf
        
    def process_frame(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Process single frame and return best detection"""
        all_detections = []
        
        # ArUco detection
        aruco_detections = self.aruco_detector.detect_markers(
            image, 
            self.camera_calibration.intrinsic_matrix,
            self.camera_calibration.distortion_coeffs
        )
        all_detections.extend(aruco_detections)
        
        # YOLO detection (if available)
        if self.yolo_detector is not None:
            yolo_detections = self.yolo_detector.detect_objects(image)
            all_detections.extend(yolo_detections)
            
        # Template detection (if available)
        if self.template_detector is not None:
            template_detections = self.template_detector.detect_template(image)
            all_detections.extend(template_detections)
            
        # Fuse detections
        best_detection = self.fuse_detections(all_detections)
        
        # Update tracking
        if best_detection is not None:
            velocity = self.optical_flow_tracker.update(image, best_detection)
            best_detection = self.update_with_tracking(best_detection, velocity)
            
        # Add to history
        self.detection_history.append(best_detection)
        if len(self.detection_history) > self.max_history_length:
            self.detection_history.pop(0)
            
        return best_detection
        
    def fuse_detections(self, detections: List[DetectionResult]) -> Optional[DetectionResult]:
        """Fuse multiple detections into single best estimate"""
        if not detections:
            return None
            
        # Group nearby detections
        groups = self.group_detections(detections, distance_threshold=50)
        
        # Find best group (highest average confidence)
        best_group = max(groups, key=lambda g: np.mean([d.confidence for d in g]))
        
        # Combine detections in best group
        if len(best_group) == 1:
            return best_group[0]
        else:
            return self.combine_detections(best_group)
            
    def group_detections(self, detections: List[DetectionResult], 
                        distance_threshold: float) -> List[List[DetectionResult]]:
        """Group nearby detections"""
        groups = []
        
        for detection in detections:
            added_to_group = False
            
            for group in groups:
                # Check if detection is close to any in the group
                for group_detection in group:
                    distance = np.linalg.norm(
                        np.array(detection.center) - np.array(group_detection.center)
                    )
                    
                    if distance < distance_threshold:
                        group.append(detection)
                        added_to_group = True
                        break
                        
                if added_to_group:
                    break
                    
            if not added_to_group:
                groups.append([detection])
                
        return groups
        
    def combine_detections(self, detections: List[DetectionResult]) -> DetectionResult:
        """Combine multiple detections into single detection"""
        # Weighted average based on confidence
        total_confidence = sum(d.confidence for d in detections)
        
        # Weighted center
        center_x = sum(d.center[0] * d.confidence for d in detections) / total_confidence
        center_y = sum(d.center[1] * d.confidence for d in detections) / total_confidence
        
        # Average corners
        all_corners = np.concatenate([d.corners for d in detections])
        avg_corners = np.mean(all_corners.reshape(-1, 4, 2), axis=0)
        
        # Best detection properties
        best_detection = max(detections, key=lambda d: d.confidence)
        
        return DetectionResult(
            center=(int(center_x), int(center_y)),
            corners=avg_corners,
            area=best_detection.area,
            confidence=np.mean([d.confidence for d in detections]),
            distance_estimate=np.mean([d.distance_estimate for d in detections]),
            orientation=best_detection.orientation,
            timestamp=time.time()
        )
        
    def update_with_tracking(self, detection: DetectionResult, 
                           velocity: np.ndarray) -> DetectionResult:
        """Update detection with Kalman filter tracking"""
        # Predict
        prediction = self.kalman_filter.predict()
        
        # Update with measurement
        measurement = np.array([detection.center[0], detection.center[1]], dtype=np.float32)
        self.kalman_filter.correct(measurement)
        
        # Get corrected state
        corrected_state = self.kalman_filter.statePost
        
        # Update detection with corrected position
        corrected_center = (int(corrected_state[0]), int(corrected_state[1]))
        
        return DetectionResult(
            center=corrected_center,
            corners=detection.corners,
            area=detection.area,
            confidence=detection.confidence,
            distance_estimate=detection.distance_estimate,
            orientation=detection.orientation,
            timestamp=detection.timestamp
        )
        
    def visualize_detection(self, image: np.ndarray, 
                           detection: DetectionResult) -> np.ndarray:
        """Visualize detection on image"""
        if detection is None:
            return image
            
        result_image = image.copy()
        
        # Draw corners
        cv2.polylines(result_image, [detection.corners.astype(int)], 
                     True, (0, 255, 0), 2)
        
        # Draw center
        cv2.circle(result_image, detection.center, 5, (0, 0, 255), -1)
        
        # Draw confidence and distance
        text = f"Conf: {detection.confidence:.2f}, Dist: {detection.distance_estimate:.1f}m"
        cv2.putText(result_image, text, 
                   (detection.center[0] - 50, detection.center[1] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return result_image

def main():
    """Test the vision system"""
    # Create dummy camera calibration
    camera_calibration = CameraCalibration(
        intrinsic_matrix=np.array([
            [800, 0, 320],
            [0, 800, 240],
            [0, 0, 1]
        ], dtype=np.float32),
        distortion_coeffs=np.zeros(4, dtype=np.float32),
        image_size=(640, 480),
        focal_length=800.0
    )
    
    # Initialize vision system
    vision_system = VisionSystem(camera_calibration)
    
    # Test with camera (if available)
    cap = cv2.VideoCapture(0)
    
    if cap.isOpened():
        logger.info("Starting camera test...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Process frame
            detection = vision_system.process_frame(frame)
            
            # Visualize
            result_frame = vision_system.visualize_detection(frame, detection)
            
            cv2.imshow('Charging Pad Detection', result_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
    else:
        logger.info("No camera available for testing")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()