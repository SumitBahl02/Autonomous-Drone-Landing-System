#!/usr/bin/env python3
"""
Autonomous Drone Landing System - Main Flight Controller
Author: Sumit Bahl (2022eeb1217)
Description: Main control system for autonomous drone landing on RF charging pad
"""

import numpy as np
import cv2
import time
import threading
from dataclasses import dataclass
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DroneState:
    """Represents the current state of the drone"""
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    attitude: np.ndarray  # [roll, pitch, yaw] in radians
    battery_level: float  # Battery percentage (0-100)
    is_armed: bool
    flight_mode: str

@dataclass
class ChargingPadTarget:
    """Represents detected charging pad information"""
    position: np.ndarray  # [x, y, z] relative to drone
    orientation: float    # Pad orientation in radians
    confidence: float     # Detection confidence (0-1)
    distance: float       # Distance to pad in meters

class ExtendedKalmanFilter:
    """Extended Kalman Filter for state estimation"""
    
    def __init__(self):
        # State vector: [x, y, z, vx, vy, vz, roll, pitch, yaw]
        self.state = np.zeros(9)
        self.P = np.eye(9) * 0.1  # Covariance matrix
        self.Q = np.eye(9) * 0.01  # Process noise
        self.R = np.eye(6) * 0.1   # Measurement noise
        
    def predict(self, dt: float, control_input: np.ndarray):
        """Predict step of EKF"""
        # Simple kinematic model
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt  # Position = position + velocity * dt
        
        # Update state
        self.state = F @ self.state + self.process_control_input(control_input, dt)
        self.P = F @ self.P @ F.T + self.Q
        
    def update(self, measurement: np.ndarray):
        """Update step of EKF"""
        # Measurement model (position and attitude)
        H = np.zeros((6, 9))
        H[0:3, 0:3] = np.eye(3)  # Position measurements
        H[3:6, 6:9] = np.eye(3)  # Attitude measurements
        
        # Innovation
        y = measurement - H @ self.state
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update
        self.state = self.state + K @ y
        self.P = (np.eye(9) - K @ H) @ self.P
        
    def process_control_input(self, control: np.ndarray, dt: float) -> np.ndarray:
        """Process control input (thrust and torques)"""
        control_effect = np.zeros(9)
        # Simplified control mapping
        control_effect[3:6] = control[0:3] * dt  # Acceleration to velocity
        control_effect[6:9] = control[3:6] * dt  # Angular acceleration to angular velocity
        return control_effect

class PIDController:
    """PID Controller for position and attitude control"""
    
    def __init__(self, kp: float, ki: float, kd: float, max_output: float = 1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = max_output
        
        self.integral = 0.0
        self.previous_error = 0.0
        self.last_time = time.time()
        
    def update(self, setpoint: float, current_value: float) -> float:
        """Compute PID output"""
        current_time = time.time()
        dt = current_time - self.last_time
        
        if dt <= 0.0:
            dt = 1e-6
            
        error = setpoint - current_value
        
        # Proportional term
        p_term = self.kp * error
        
        # Integral term
        self.integral += error * dt
        i_term = self.ki * self.integral
        
        # Derivative term
        d_term = self.kd * (error - self.previous_error) / dt
        
        # Combine terms
        output = p_term + i_term + d_term
        
        # Clamp output
        output = np.clip(output, -self.max_output, self.max_output)
        
        # Update for next iteration
        self.previous_error = error
        self.last_time = current_time
        
        return output
        
    def reset(self):
        """Reset PID controller state"""
        self.integral = 0.0
        self.previous_error = 0.0
        self.last_time = time.time()

class ComputerVisionDetector:
    """Computer vision system for charging pad detection"""
    
    def __init__(self):
        self.cascade_classifier = None
        self.yolo_net = None
        self.initialize_detectors()
        
    def initialize_detectors(self):
        """Initialize detection algorithms"""
        try:
            # Initialize YOLO (simplified for demo)
            logger.info("Initializing computer vision detectors...")
            # In real implementation, load YOLO weights and config
            pass
        except Exception as e:
            logger.error(f"Failed to initialize detectors: {e}")
            
    def detect_charging_pad(self, image: np.ndarray) -> Optional[ChargingPadTarget]:
        """Detect charging pad in camera image"""
        if image is None:
            return None
            
        # Convert to grayscale for processing
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Filter by area
            area = cv2.contourArea(contour)
            if area < 1000:  # Minimum area threshold
                continue
                
            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if it's roughly circular/square (charging pad shape)
            if len(approx) >= 4:
                # Calculate centroid
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Estimate distance based on contour size (simplified)
                    distance = self.estimate_distance_from_size(area)
                    
                    # Convert pixel coordinates to relative position
                    height, width = image.shape[:2]
                    rel_x = (cx - width/2) / width
                    rel_y = (cy - height/2) / height
                    
                    target = ChargingPadTarget(
                        position=np.array([rel_x, rel_y, distance]),
                        orientation=0.0,  # Could be calculated from shape analysis
                        confidence=0.8,   # Simplified confidence
                        distance=distance
                    )
                    
                    return target
                    
        return None
        
    def estimate_distance_from_size(self, contour_area: float) -> float:
        """Estimate distance to charging pad based on apparent size"""
        # Simplified distance estimation
        # In real implementation, this would use known pad size and camera calibration
        known_pad_area = 10000  # pixels when at 1 meter
        estimated_distance = np.sqrt(known_pad_area / contour_area)
        return max(0.5, min(50.0, estimated_distance))  # Clamp between 0.5m and 50m

class RFDirectionFinder:
    """RF Direction Finding system for precise localization"""
    
    def __init__(self):
        self.calibration_data = {}
        self.antenna_positions = np.array([
            [0.1, 0.0, 0.0],   # Antenna 1
            [-0.1, 0.0, 0.0],  # Antenna 2
            [0.0, 0.1, 0.0],   # Antenna 3
            [0.0, -0.1, 0.0]   # Antenna 4
        ])
        
    def calculate_direction(self, signal_strengths: np.ndarray) -> Tuple[float, float]:
        """Calculate direction to RF source using MUSIC algorithm"""
        # Simplified MUSIC implementation
        # In real implementation, this would be much more complex
        
        if len(signal_strengths) != 4:
            raise ValueError("Expected 4 signal strength values")
            
        # Normalize signal strengths
        normalized_signals = signal_strengths / np.max(signal_strengths)
        
        # Simple triangulation (simplified for demo)
        # Real MUSIC algorithm would involve eigenvalue decomposition
        x_component = (normalized_signals[0] - normalized_signals[1])
        y_component = (normalized_signals[2] - normalized_signals[3])
        
        # Calculate azimuth and elevation
        azimuth = np.arctan2(y_component, x_component)
        elevation = np.arctan2(np.sqrt(x_component**2 + y_component**2), 
                              np.mean(normalized_signals))
        
        return azimuth, elevation
        
    def triangulate_position(self, directions: list, positions: list) -> np.ndarray:
        """Triangulate position using multiple direction measurements"""
        # Simplified triangulation
        # Real implementation would use least squares or other optimization
        
        if len(directions) < 2:
            raise ValueError("Need at least 2 direction measurements")
            
        # Simple 2D triangulation (assuming z=0 for ground-based charging pad)
        lines = []
        for direction, position in zip(directions, positions):
            azimuth = direction[0]
            # Create line equation: y - y0 = m(x - x0)
            slope = np.tan(azimuth)
            lines.append((slope, position[0], position[1]))
            
        # Find intersection of first two lines
        m1, x1, y1 = lines[0]
        m2, x2, y2 = lines[1]
        
        if abs(m1 - m2) < 1e-6:  # Parallel lines
            return np.array([0, 0, 0])
            
        # Intersection point
        x_intersect = (y2 - y1 + m1*x1 - m2*x2) / (m1 - m2)
        y_intersect = y1 + m1*(x_intersect - x1)
        
        return np.array([x_intersect, y_intersect, 0])

class AutonomousLandingController:
    """Main controller for autonomous landing system"""
    
    def __init__(self):
        self.drone_state = DroneState(
            position=np.zeros(3),
            velocity=np.zeros(3),
            attitude=np.zeros(3),
            battery_level=100.0,
            is_armed=False,
            flight_mode="MANUAL"
        )
        
        # Initialize subsystems
        self.ekf = ExtendedKalmanFilter()
        self.vision_detector = ComputerVisionDetector()
        self.rf_finder = RFDirectionFinder()
        
        # PID controllers for position control
        self.x_controller = PIDController(kp=1.0, ki=0.1, kd=0.05, max_output=5.0)
        self.y_controller = PIDController(kp=1.0, ki=0.1, kd=0.05, max_output=5.0)
        self.z_controller = PIDController(kp=2.0, ki=0.2, kd=0.1, max_output=10.0)
        self.yaw_controller = PIDController(kp=1.5, ki=0.05, kd=0.02, max_output=1.0)
        
        # Landing state machine
        self.landing_state = "SEARCH"  # SEARCH, APPROACH, PRECISION, LANDING, COMPLETE
        self.target_pad = None
        
        # Safety parameters
        self.min_battery_level = 20.0
        self.max_landing_attempts = 3
        self.landing_attempts = 0
        
        logger.info("Autonomous Landing Controller initialized")
        
    def update_sensors(self, sensor_data: dict):
        """Update system with latest sensor data"""
        # Update drone state from sensor data
        self.drone_state.position = sensor_data.get('position', self.drone_state.position)
        self.drone_state.velocity = sensor_data.get('velocity', self.drone_state.velocity)
        self.drone_state.attitude = sensor_data.get('attitude', self.drone_state.attitude)
        self.drone_state.battery_level = sensor_data.get('battery', self.drone_state.battery_level)
        
        # Update EKF with measurements
        measurement = np.concatenate([
            self.drone_state.position,
            self.drone_state.attitude
        ])
        self.ekf.update(measurement)
        
    def process_camera_frame(self, image: np.ndarray):
        """Process camera frame for charging pad detection"""
        self.target_pad = self.vision_detector.detect_charging_pad(image)
        
        if self.target_pad and self.target_pad.confidence > 0.7:
            logger.info(f"Charging pad detected at distance: {self.target_pad.distance:.2f}m")
            
    def process_rf_signals(self, signal_strengths: np.ndarray):
        """Process RF signals for direction finding"""
        try:
            azimuth, elevation = self.rf_finder.calculate_direction(signal_strengths)
            logger.debug(f"RF Direction - Azimuth: {np.degrees(azimuth):.1f}°, "
                        f"Elevation: {np.degrees(elevation):.1f}°")
        except Exception as e:
            logger.error(f"RF processing error: {e}")
            
    def execute_landing_sequence(self) -> dict:
        """Execute autonomous landing sequence"""
        control_commands = {
            'thrust': 0.0,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'mode': 'STABILIZE'
        }
        
        # Safety checks
        if not self.safety_checks():
            control_commands['mode'] = 'RTL'  # Return to Launch
            return control_commands
            
        # State machine for landing sequence
        if self.landing_state == "SEARCH":
            control_commands = self.search_for_pad()
            
        elif self.landing_state == "APPROACH":
            control_commands = self.approach_pad()
            
        elif self.landing_state == "PRECISION":
            control_commands = self.precision_positioning()
            
        elif self.landing_state == "LANDING":
            control_commands = self.execute_landing()
            
        elif self.landing_state == "COMPLETE":
            control_commands = self.landing_complete()
            
        return control_commands
        
    def safety_checks(self) -> bool:
        """Perform safety checks before continuing"""
        # Battery check
        if self.drone_state.battery_level < self.min_battery_level:
            logger.warning("Low battery - aborting landing sequence")
            return False
            
        # Altitude check
        if self.drone_state.position[2] < 0.5:  # Too close to ground
            logger.warning("Altitude too low for safe operation")
            return False
            
        # Maximum attempts check
        if self.landing_attempts >= self.max_landing_attempts:
            logger.warning("Maximum landing attempts reached")
            return False
            
        return True
        
    def search_for_pad(self) -> dict:
        """Search for charging pad"""
        if self.target_pad and self.target_pad.confidence > 0.8:
            self.landing_state = "APPROACH"
            logger.info("Charging pad found - transitioning to approach")
            
        # Search pattern - slow circular motion
        return {
            'thrust': 0.5,  # Maintain altitude
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.1,     # Slow rotation to search
            'mode': 'GUIDED'
        }
        
    def approach_pad(self) -> dict:
        """Approach the charging pad"""
        if not self.target_pad:
            self.landing_state = "SEARCH"
            return self.search_for_pad()
            
        if self.target_pad.distance < 2.0:  # Close enough for precision
            self.landing_state = "PRECISION"
            logger.info("Close to pad - transitioning to precision mode")
            
        # Move towards pad
        target_x = self.target_pad.position[0] * 5.0  # Scale factor
        target_y = self.target_pad.position[1] * 5.0
        
        roll_cmd = self.y_controller.update(0, target_y)
        pitch_cmd = self.x_controller.update(0, target_x)
        
        return {
            'thrust': 0.5,
            'roll': roll_cmd,
            'pitch': pitch_cmd,
            'yaw': 0.0,
            'mode': 'GUIDED'
        }
        
    def precision_positioning(self) -> dict:
        """Precision positioning over charging pad"""
        if not self.target_pad:
            self.landing_state = "SEARCH"
            return self.search_for_pad()
            
        # Check if centered and ready to land
        position_error = np.linalg.norm(self.target_pad.position[:2])
        if position_error < 0.1 and self.drone_state.position[2] < 1.5:
            self.landing_state = "LANDING"
            logger.info("Positioned over pad - beginning descent")
            
        # Fine position control
        roll_cmd = self.y_controller.update(0, self.target_pad.position[1])
        pitch_cmd = self.x_controller.update(0, self.target_pad.position[0])
        
        return {
            'thrust': 0.4,  # Slight descent
            'roll': roll_cmd * 0.5,  # Reduced gains for precision
            'pitch': pitch_cmd * 0.5,
            'yaw': 0.0,
            'mode': 'GUIDED'
        }
        
    def execute_landing(self) -> dict:
        """Execute final landing"""
        if self.drone_state.position[2] < 0.2:  # Landed
            self.landing_state = "COMPLETE"
            logger.info("Landing complete!")
            
        # Slow descent with position hold
        return {
            'thrust': 0.1,  # Slow descent
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'mode': 'LAND'
        }
        
    def landing_complete(self) -> dict:
        """Landing sequence complete"""
        return {
            'thrust': 0.0,
            'roll': 0.0,
            'pitch': 0.0,
            'yaw': 0.0,
            'mode': 'DISARM'
        }
        
    def get_system_status(self) -> dict:
        """Get current system status"""
        return {
            'landing_state': self.landing_state,
            'battery_level': self.drone_state.battery_level,
            'altitude': self.drone_state.position[2],
            'target_detected': self.target_pad is not None,
            'landing_attempts': self.landing_attempts,
            'position': self.drone_state.position.tolist(),
            'attitude': np.degrees(self.drone_state.attitude).tolist()
        }

def main():
    """Main function for testing the landing controller"""
    controller = AutonomousLandingController()
    
    # Simulate sensor data for testing
    test_sensor_data = {
        'position': np.array([0.0, 0.0, 10.0]),
        'velocity': np.array([0.0, 0.0, 0.0]),
        'attitude': np.array([0.0, 0.0, 0.0]),
        'battery': 85.0
    }
    
    # Simulate camera image (placeholder)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test main control loop
    for i in range(10):
        controller.update_sensors(test_sensor_data)
        controller.process_camera_frame(test_image)
        
        commands = controller.execute_landing_sequence()
        status = controller.get_system_status()
        
        logger.info(f"Step {i+1}: State={status['landing_state']}, "
                   f"Alt={status['altitude']:.1f}m")
        
        time.sleep(0.1)

if __name__ == "__main__":
    main()