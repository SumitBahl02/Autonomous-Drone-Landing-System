#!/usr/bin/env python3
"""
Drone Landing Simulation using Gazebo/AirSim
Author: Sumit Bahl (2022eeb1217)
Description: Comprehensive simulation environment for testing autonomous landing
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
import logging
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import json

logger = logging.getLogger(__name__)

class WeatherCondition(Enum):
    """Weather conditions for simulation"""
    CLEAR = "clear"
    WINDY = "windy"
    RAINY = "rainy"
    FOG = "fog"
    NIGHT = "night"

@dataclass
class SimulationConfig:
    """Simulation configuration parameters"""
    # Environment
    world_size: Tuple[float, float, float] = (100.0, 100.0, 50.0)  # meters
    wind_speed: float = 0.0  # m/s
    wind_direction: float = 0.0  # degrees
    weather: WeatherCondition = WeatherCondition.CLEAR
    
    # Drone parameters
    drone_mass: float = 2.0  # kg
    max_thrust: float = 30.0  # N
    drag_coefficient: float = 0.47
    
    # Simulation parameters
    dt: float = 0.01  # time step in seconds
    max_simulation_time: float = 300.0  # 5 minutes
    real_time_factor: float = 1.0
    
    # Noise parameters
    sensor_noise_std: float = 0.01
    actuator_noise_std: float = 0.005
    
    # Landing parameters
    landing_zone_radius: float = 0.5  # meters
    success_radius: float = 0.1  # meters
    max_landing_velocity: float = 0.5  # m/s

@dataclass
class DroneState:
    """Complete drone state"""
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    acceleration: np.ndarray  # [ax, ay, az] in m/s²
    attitude: np.ndarray  # [roll, pitch, yaw] in radians
    angular_velocity: np.ndarray  # [p, q, r] in rad/s
    motor_speeds: np.ndarray  # [m1, m2, m3, m4] in RPM
    battery_level: float  # 0-100%

class DronePhysics:
    """Drone physics simulation"""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.gravity = 9.81  # m/s²
        
        # Aerodynamic parameters
        self.rotor_diameter = 0.2  # meters
        self.rotor_area = np.pi * (self.rotor_diameter / 2)**2
        self.air_density = 1.225  # kg/m³
        
        # Motor parameters
        self.motor_time_constant = 0.02  # seconds
        self.thrust_coefficient = 1e-5
        self.torque_coefficient = 1e-7
        
    def calculate_thrust_and_torque(self, motor_speeds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate thrust and torque from motor speeds"""
        # Thrust calculation (simplified)
        thrusts = self.thrust_coefficient * motor_speeds**2
        
        # Torque calculation
        torques = self.torque_coefficient * motor_speeds**2
        
        # Motor layout: X configuration
        # Motor 1: Front-right (CW)
        # Motor 2: Back-left (CW)  
        # Motor 3: Front-left (CCW)
        # Motor 4: Back-right (CCW)
        
        arm_length = 0.25  # meters
        
        # Total thrust (upward)
        total_thrust = np.sum(thrusts)
        
        # Roll torque (around x-axis)
        roll_torque = arm_length * (thrusts[2] + thrusts[1] - thrusts[0] - thrusts[3])
        
        # Pitch torque (around y-axis)
        pitch_torque = arm_length * (thrusts[1] + thrusts[3] - thrusts[0] - thrusts[2])
        
        # Yaw torque (around z-axis)
        yaw_torque = torques[0] + torques[1] - torques[2] - torques[3]
        
        forces = np.array([0, 0, total_thrust])
        moments = np.array([roll_torque, pitch_torque, yaw_torque])
        
        return forces, moments
        
    def calculate_aerodynamic_forces(self, velocity: np.ndarray, attitude: np.ndarray) -> np.ndarray:
        """Calculate aerodynamic drag forces"""
        # Rotation matrix from body to world frame
        roll, pitch, yaw = attitude
        
        # Simplified drag calculation
        drag_force = -0.5 * self.air_density * self.config.drag_coefficient * \
                    self.rotor_area * velocity * np.linalg.norm(velocity)
        
        return drag_force
        
    def calculate_wind_forces(self, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Calculate wind disturbance forces"""
        # Wind velocity in world frame
        wind_angle = np.radians(self.config.wind_direction)
        wind_velocity = self.config.wind_speed * np.array([
            np.cos(wind_angle), np.sin(wind_angle), 0
        ])
        
        # Relative velocity due to wind
        relative_velocity = wind_velocity - velocity
        
        # Wind force (simplified)
        wind_force = 0.5 * self.air_density * self.config.drag_coefficient * \
                    self.rotor_area * relative_velocity * np.linalg.norm(relative_velocity)
        
        return wind_force
        
    def update_dynamics(self, state: DroneState, motor_commands: np.ndarray, dt: float) -> DroneState:
        """Update drone dynamics for one time step"""
        # Motor dynamics (first-order lag)
        motor_speeds_dot = (motor_commands - state.motor_speeds) / self.motor_time_constant
        new_motor_speeds = state.motor_speeds + motor_speeds_dot * dt
        
        # Calculate forces and moments
        thrust_forces, moments = self.calculate_thrust_and_torque(new_motor_speeds)
        drag_forces = self.calculate_aerodynamic_forces(state.velocity, state.attitude)
        wind_forces = self.calculate_wind_forces(state.position, state.velocity)
        
        # Total forces in body frame
        body_forces = thrust_forces
        
        # Convert to world frame
        roll, pitch, yaw = state.attitude
        rotation_matrix = self.euler_to_rotation_matrix(roll, pitch, yaw)
        world_forces = rotation_matrix @ body_forces
        
        # Add gravity, drag, and wind
        total_forces = world_forces + np.array([0, 0, -self.config.drone_mass * self.gravity])
        total_forces += drag_forces + wind_forces
        
        # Acceleration
        acceleration = total_forces / self.config.drone_mass
        
        # Angular acceleration (simplified)
        inertia = np.array([0.01, 0.01, 0.02])  # kg⋅m²
        angular_acceleration = moments / inertia
        
        # Update state
        new_state = DroneState(
            position=state.position + state.velocity * dt,
            velocity=state.velocity + acceleration * dt,
            acceleration=acceleration,
            attitude=state.attitude + state.angular_velocity * dt,
            angular_velocity=state.angular_velocity + angular_acceleration * dt,
            motor_speeds=new_motor_speeds,
            battery_level=state.battery_level - 0.001  # Simple battery drain
        )
        
        return new_state
        
    def euler_to_rotation_matrix(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        """Convert Euler angles to rotation matrix"""
        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        
        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp, cp*sr, cp*cr]
        ])
        
        return R

class SensorSimulator:
    """Simulate various sensors"""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        
    def simulate_gps(self, true_position: np.ndarray) -> np.ndarray:
        """Simulate GPS measurements"""
        noise = np.random.normal(0, self.config.sensor_noise_std * 10, 3)  # Higher noise for GPS
        noise[2] *= 2  # Altitude typically has more noise
        return true_position + noise
        
    def simulate_imu(self, true_acceleration: np.ndarray, 
                    true_angular_velocity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate IMU measurements"""
        accel_noise = np.random.normal(0, self.config.sensor_noise_std, 3)
        gyro_noise = np.random.normal(0, self.config.sensor_noise_std * 0.1, 3)
        
        measured_accel = true_acceleration + accel_noise
        measured_gyro = true_angular_velocity + gyro_noise
        
        return measured_accel, measured_gyro
        
    def simulate_barometer(self, true_altitude: float) -> float:
        """Simulate barometric altimeter"""
        noise = np.random.normal(0, self.config.sensor_noise_std * 5)
        return true_altitude + noise
        
    def simulate_lidar(self, true_altitude: float) -> float:
        """Simulate LiDAR altimeter"""
        noise = np.random.normal(0, self.config.sensor_noise_std)
        return max(0.1, true_altitude + noise)  # LiDAR has minimum range
        
    def simulate_camera(self, drone_position: np.ndarray, 
                       pad_position: np.ndarray) -> Optional[Dict]:
        """Simulate camera detection of charging pad"""
        relative_position = pad_position - drone_position
        distance = np.linalg.norm(relative_position)
        
        # Camera field of view and range limits
        max_detection_range = 20.0  # meters
        fov_angle = np.radians(60)  # 60 degree field of view
        
        if distance > max_detection_range:
            return None
            
        # Check if pad is in field of view
        # Simplified: assume camera points downward
        if abs(relative_position[0]) > distance * np.tan(fov_angle/2) or \
           abs(relative_position[1]) > distance * np.tan(fov_angle/2):
            return None
            
        # Add noise based on distance and weather
        noise_factor = 1.0
        if self.config.weather == WeatherCondition.FOG:
            noise_factor = 3.0
        elif self.config.weather == WeatherCondition.RAINY:
            noise_factor = 2.0
        elif self.config.weather == WeatherCondition.NIGHT:
            noise_factor = 2.5
            
        position_noise = np.random.normal(0, self.config.sensor_noise_std * 
                                        noise_factor * distance, 2)
        
        # Convert to camera coordinates (pixels)
        # Simplified camera model
        focal_length = 800  # pixels
        image_center = np.array([320, 240])  # image center
        
        if relative_position[2] != 0:
            pixel_x = focal_length * relative_position[0] / (-relative_position[2]) + image_center[0]
            pixel_y = focal_length * relative_position[1] / (-relative_position[2]) + image_center[1]
        else:
            pixel_x, pixel_y = image_center
            
        # Add pixel noise
        pixel_x += position_noise[0]
        pixel_y += position_noise[1]
        
        # Confidence based on distance and weather
        base_confidence = max(0.1, 1.0 - distance / max_detection_range)
        weather_factor = 1.0
        if self.config.weather == WeatherCondition.FOG:
            weather_factor = 0.3
        elif self.config.weather == WeatherCondition.RAINY:
            weather_factor = 0.6
        elif self.config.weather == WeatherCondition.NIGHT:
            weather_factor = 0.5
            
        confidence = base_confidence * weather_factor
        
        return {
            'detected': True,
            'pixel_x': pixel_x,
            'pixel_y': pixel_y,
            'distance_estimate': distance + np.random.normal(0, distance * 0.1),
            'confidence': confidence
        }

class LandingSimulation:
    """Main simulation class"""
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.physics = DronePhysics(config)
        self.sensors = SensorSimulator(config)
        
        # Simulation state
        self.time = 0.0
        self.drone_state = self.initialize_drone_state()
        self.charging_pad_position = np.array([0.0, 0.0, 0.0])
        
        # Data logging
        self.trajectory_log = []
        self.sensor_log = []
        self.control_log = []
        
    def initialize_drone_state(self) -> DroneState:
        """Initialize drone at starting position"""
        # Start at random position above the landing zone
        start_x = np.random.uniform(-10, 10)
        start_y = np.random.uniform(-10, 10)
        start_z = np.random.uniform(10, 20)
        
        return DroneState(
            position=np.array([start_x, start_y, start_z]),
            velocity=np.zeros(3),
            acceleration=np.zeros(3),
            attitude=np.zeros(3),  # level flight
            angular_velocity=np.zeros(3),
            motor_speeds=np.ones(4) * 1000,  # 1000 RPM hover
            battery_level=100.0
        )
        
    def run_simulation(self, controller_func, max_time: Optional[float] = None) -> Dict:
        """Run complete simulation"""
        logger.info("Starting landing simulation...")
        
        if max_time is None:
            max_time = self.config.max_simulation_time
            
        # Simulation loop
        while self.time < max_time:
            # Get sensor measurements
            sensor_data = self.get_sensor_measurements()
            
            # Run controller
            motor_commands = controller_func(sensor_data, self.time)
            
            # Add actuator noise
            motor_noise = np.random.normal(0, self.config.actuator_noise_std, 4)
            motor_commands += motor_noise
            
            # Clamp motor commands
            motor_commands = np.clip(motor_commands, 0, 2000)  # 0-2000 RPM
            
            # Update physics
            self.drone_state = self.physics.update_dynamics(
                self.drone_state, motor_commands, self.config.dt)
            
            # Log data
            self.log_data(sensor_data, motor_commands)
            
            # Check termination conditions
            result = self.check_termination_conditions()
            if result is not None:
                return result
                
            # Update time
            self.time += self.config.dt
            
            # Real-time factor
            if self.config.real_time_factor > 0:
                time.sleep(self.config.dt / self.config.real_time_factor)
                
        # Simulation timeout
        return self.evaluate_performance("timeout")
        
    def get_sensor_measurements(self) -> Dict:
        """Get all sensor measurements"""
        # GPS
        gps_position = self.sensors.simulate_gps(self.drone_state.position)
        
        # IMU
        imu_accel, imu_gyro = self.sensors.simulate_imu(
            self.drone_state.acceleration, self.drone_state.angular_velocity)
        
        # Altimeters
        barometer_alt = self.sensors.simulate_barometer(self.drone_state.position[2])
        lidar_alt = self.sensors.simulate_lidar(self.drone_state.position[2])
        
        # Camera
        camera_detection = self.sensors.simulate_camera(
            self.drone_state.position, self.charging_pad_position)
        
        return {
            'gps': {
                'position': gps_position,
                'valid': True
            },
            'imu': {
                'acceleration': imu_accel,
                'angular_velocity': imu_gyro,
                'attitude': self.drone_state.attitude  # Assume attitude estimation available
            },
            'barometer': {
                'altitude': barometer_alt,
                'valid': True
            },
            'lidar': {
                'altitude': lidar_alt,
                'valid': lidar_alt > 0.1
            },
            'camera': camera_detection,
            'battery': self.drone_state.battery_level,
            'motor_speeds': self.drone_state.motor_speeds,
            'timestamp': self.time
        }
        
    def log_data(self, sensor_data: Dict, motor_commands: np.ndarray):
        """Log simulation data"""
        self.trajectory_log.append({
            'time': self.time,
            'position': self.drone_state.position.copy(),
            'velocity': self.drone_state.velocity.copy(),
            'attitude': self.drone_state.attitude.copy(),
            'motor_speeds': self.drone_state.motor_speeds.copy()
        })
        
        self.sensor_log.append({
            'time': self.time,
            'sensor_data': sensor_data.copy()
        })
        
        self.control_log.append({
            'time': self.time,
            'motor_commands': motor_commands.copy()
        })
        
    def check_termination_conditions(self) -> Optional[Dict]:
        """Check if simulation should terminate"""
        position = self.drone_state.position
        velocity = self.drone_state.velocity
        
        # Check if crashed (negative altitude)
        if position[2] < 0:
            return self.evaluate_performance("crash")
            
        # Check if successfully landed
        distance_to_pad = np.linalg.norm(position[:2] - self.charging_pad_position[:2])
        if (position[2] < 0.2 and  # Close to ground
            distance_to_pad < self.config.success_radius and  # Within success radius
            np.linalg.norm(velocity) < self.config.max_landing_velocity):  # Slow enough
            return self.evaluate_performance("success")
            
        # Check if out of bounds
        if (abs(position[0]) > self.config.world_size[0]/2 or
            abs(position[1]) > self.config.world_size[1]/2 or
            position[2] > self.config.world_size[2]):
            return self.evaluate_performance("out_of_bounds")
            
        # Check battery
        if self.drone_state.battery_level < 5.0:
            return self.evaluate_performance("low_battery")
            
        return None
        
    def evaluate_performance(self, termination_reason: str) -> Dict:
        """Evaluate simulation performance"""
        final_position = self.drone_state.position
        final_velocity = self.drone_state.velocity
        
        # Calculate metrics
        landing_accuracy = np.linalg.norm(final_position[:2] - self.charging_pad_position[:2])
        landing_velocity = np.linalg.norm(final_velocity)
        simulation_time = self.time
        battery_used = 100.0 - self.drone_state.battery_level
        
        # Success criteria
        success = (termination_reason == "success")
        
        return {
            'success': success,
            'termination_reason': termination_reason,
            'landing_accuracy': landing_accuracy,
            'landing_velocity': landing_velocity,
            'simulation_time': simulation_time,
            'battery_used': battery_used,
            'final_position': final_position,
            'final_velocity': final_velocity,
            'trajectory_log': self.trajectory_log,
            'sensor_log': self.sensor_log,
            'control_log': self.control_log
        }
        
    def plot_results(self, results: Dict):
        """Plot simulation results"""
        fig = plt.figure(figsize=(15, 10))
        
        # 3D trajectory plot
        ax1 = fig.add_subplot(221, projection='3d')
        trajectory = np.array([log['position'] for log in self.trajectory_log])
        
        ax1.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 'b-', linewidth=2)
        ax1.scatter(*self.charging_pad_position, color='red', s=100, marker='s', label='Charging Pad')
        ax1.scatter(*trajectory[-1], color='green' if results['success'] else 'red', 
                   s=50, marker='o', label='Final Position')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('3D Trajectory')
        ax1.legend()
        
        # Position vs time
        ax2 = fig.add_subplot(222)
        time_data = [log['time'] for log in self.trajectory_log]
        ax2.plot(time_data, trajectory[:, 0], label='X')
        ax2.plot(time_data, trajectory[:, 1], label='Y')
        ax2.plot(time_data, trajectory[:, 2], label='Z')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Position (m)')
        ax2.set_title('Position vs Time')
        ax2.legend()
        ax2.grid(True)
        
        # Velocity vs time
        ax3 = fig.add_subplot(223)
        velocity_data = np.array([log['velocity'] for log in self.trajectory_log])
        ax3.plot(time_data, velocity_data[:, 0], label='Vx')
        ax3.plot(time_data, velocity_data[:, 1], label='Vy')
        ax3.plot(time_data, velocity_data[:, 2], label='Vz')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Velocity (m/s)')
        ax3.set_title('Velocity vs Time')
        ax3.legend()
        ax3.grid(True)
        
        # Motor commands vs time
        ax4 = fig.add_subplot(224)
        motor_data = np.array([log['motor_commands'] for log in self.control_log])
        time_control = [log['time'] for log in self.control_log]
        for i in range(4):
            ax4.plot(time_control, motor_data[:, i], label=f'Motor {i+1}')
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Motor Speed (RPM)')
        ax4.set_title('Motor Commands vs Time')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary
        print(f"\n{'='*50}")
        print(f"SIMULATION RESULTS")
        print(f"{'='*50}")
        print(f"Success: {results['success']}")
        print(f"Termination Reason: {results['termination_reason']}")
        print(f"Landing Accuracy: {results['landing_accuracy']:.3f} m")
        print(f"Landing Velocity: {results['landing_velocity']:.3f} m/s")
        print(f"Simulation Time: {results['simulation_time']:.1f} s")
        print(f"Battery Used: {results['battery_used']:.1f}%")
        print(f"Final Position: [{results['final_position'][0]:.2f}, "
              f"{results['final_position'][1]:.2f}, {results['final_position'][2]:.2f}] m")

def simple_controller(sensor_data: Dict, time: float) -> np.ndarray:
    """Simple PID controller for testing"""
    # Extract position from GPS
    current_pos = sensor_data['gps']['position']
    target_pos = np.array([0.0, 0.0, 5.0])  # Hover 5m above pad initially
    
    # Camera-based precision landing
    if sensor_data['camera'] and sensor_data['camera']['detected']:
        if sensor_data['camera']['distance_estimate'] < 10.0:
            target_pos[2] = 1.0  # Descend for landing
        if sensor_data['camera']['distance_estimate'] < 3.0:
            target_pos[2] = 0.5  # Final approach
            
    # Simple PID control
    position_error = target_pos - current_pos
    
    # Convert to motor commands (simplified)
    base_speed = 1200  # RPM for hover
    
    # Thrust control (Z)
    thrust_gain = 100
    thrust_adjustment = thrust_gain * position_error[2]
    
    # Attitude control (X, Y)
    attitude_gain = 50
    roll_cmd = attitude_gain * position_error[1]   # Y error -> roll
    pitch_cmd = attitude_gain * position_error[0]  # X error -> pitch
    
    # Motor mixing
    motor_commands = np.array([
        base_speed + thrust_adjustment - roll_cmd + pitch_cmd,  # Front-right
        base_speed + thrust_adjustment + roll_cmd - pitch_cmd,  # Back-left
        base_speed + thrust_adjustment + roll_cmd + pitch_cmd,  # Front-left
        base_speed + thrust_adjustment - roll_cmd - pitch_cmd   # Back-right
    ])
    
    return np.clip(motor_commands, 0, 2000)

def main():
    """Run simulation tests"""
    logging.basicConfig(level=logging.INFO)
    
    # Test different weather conditions
    weather_conditions = [
        WeatherCondition.CLEAR,
        WeatherCondition.WINDY,
        WeatherCondition.RAINY,
        WeatherCondition.FOG
    ]
    
    results_summary = []
    
    for weather in weather_conditions:
        logger.info(f"Testing in {weather.value} conditions...")
        
        config = SimulationConfig(
            weather=weather,
            wind_speed=5.0 if weather == WeatherCondition.WINDY else 0.0,
            sensor_noise_std=0.02 if weather in [WeatherCondition.RAINY, WeatherCondition.FOG] else 0.01
        )
        
        # Run multiple trials
        trial_results = []
        for trial in range(5):
            sim = LandingSimulation(config)
            result = sim.run_simulation(simple_controller, max_time=120.0)
            trial_results.append(result)
            
            logger.info(f"  Trial {trial+1}: {'SUCCESS' if result['success'] else 'FAILED'} "
                       f"({result['termination_reason']}) - "
                       f"Accuracy: {result['landing_accuracy']:.3f}m")
            
        # Calculate statistics
        success_rate = sum(r['success'] for r in trial_results) / len(trial_results)
        avg_accuracy = np.mean([r['landing_accuracy'] for r in trial_results if r['success']])
        avg_time = np.mean([r['simulation_time'] for r in trial_results])
        
        results_summary.append({
            'weather': weather.value,
            'success_rate': success_rate,
            'avg_accuracy': avg_accuracy if not np.isnan(avg_accuracy) else 0.0,
            'avg_time': avg_time
        })
        
        # Plot last trial results
        if trial_results[-1]['success']:
            sim.plot_results(trial_results[-1])
            
    # Print summary
    print(f"\n{'='*60}")
    print(f"SIMULATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Weather':<15} {'Success Rate':<12} {'Avg Accuracy':<12} {'Avg Time':<10}")
    print(f"{'-'*60}")
    
    for result in results_summary:
        print(f"{result['weather']:<15} {result['success_rate']:<12.1%} "
              f"{result['avg_accuracy']:<12.3f} {result['avg_time']:<10.1f}")

if __name__ == "__main__":
    main()