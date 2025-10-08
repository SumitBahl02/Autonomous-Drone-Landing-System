#!/usr/bin/env python3
"""
Wireless RF Charging System for Autonomous Drone
Author: Sumit Bahl (2022eeb1217)
Description: RF power transfer system with adaptive impedance matching
"""

import numpy as np
import time
import logging
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import threading

logger = logging.getLogger(__name__)

class ChargingState(Enum):
    """Charging system states"""
    IDLE = "idle"
    SEARCHING = "searching"
    ALIGNMENT = "alignment"
    CHARGING = "charging"
    COMPLETE = "complete"
    ERROR = "error"

@dataclass
class ChargingParameters:
    """Charging system parameters"""
    frequency: float = 13.56e6      # Operating frequency (13.56 MHz ISM band)
    max_power: float = 50.0         # Maximum power in Watts
    target_voltage: float = 12.0    # Target charging voltage
    efficiency_threshold: float = 0.7  # Minimum efficiency threshold
    alignment_tolerance: float = 0.05   # Alignment tolerance in meters
    safety_distance: float = 0.1     # Minimum safety distance

@dataclass
class PowerMetrics:
    """Power transfer metrics"""
    transmitted_power: float
    received_power: float
    efficiency: float
    coupling_coefficient: float
    load_resistance: float
    resonant_frequency: float
    q_factor: float
    timestamp: float

class ResonantCircuit:
    """Resonant circuit model for wireless power transfer"""
    
    def __init__(self, inductance: float, capacitance: float, resistance: float):
        self.L = inductance      # Inductance in Henry
        self.C = capacitance     # Capacitance in Farad
        self.R = resistance      # Resistance in Ohm
        
        # Calculate resonant frequency
        self.f_resonant = 1.0 / (2 * np.pi * np.sqrt(self.L * self.C))
        
        # Calculate Q factor
        self.Q = (1.0 / self.R) * np.sqrt(self.L / self.C)
        
    def impedance(self, frequency: float) -> complex:
        """Calculate circuit impedance at given frequency"""
        omega = 2 * np.pi * frequency
        
        # Impedance of RLC circuit
        Z_L = 1j * omega * self.L
        Z_C = 1.0 / (1j * omega * self.C)
        Z = self.R + Z_L + Z_C
        
        return Z
        
    def power_transfer(self, source_voltage: float, frequency: float, 
                      load_resistance: float) -> Tuple[float, float]:
        """Calculate power transfer to load"""
        # Source impedance (generator)
        Z_source = self.impedance(frequency)
        
        # Total impedance including load
        Z_total = Z_source + load_resistance
        
        # Current calculation
        current = source_voltage / Z_total
        current_magnitude = abs(current)
        
        # Power calculations
        power_load = current_magnitude**2 * load_resistance
        power_total = current_magnitude**2 * abs(Z_total)
        
        return power_load, power_total

class CouplingCalculator:
    """Calculate coupling between transmitter and receiver coils"""
    
    def __init__(self, tx_coil_radius: float, rx_coil_radius: float):
        self.tx_radius = tx_coil_radius
        self.rx_radius = rx_coil_radius
        
    def mutual_inductance(self, distance: float, alignment_offset: float = 0.0) -> float:
        """Calculate mutual inductance between coils"""
        # Simplified model for circular coils
        # In practice, this would use more complex field calculations
        
        # Magnetic permeability of free space
        mu_0 = 4 * np.pi * 1e-7
        
        # Effective coupling based on distance and alignment
        distance_factor = 1.0 / (1.0 + (distance / self.tx_radius)**3)
        alignment_factor = np.exp(-(alignment_offset / self.tx_radius)**2)
        
        # Mutual inductance approximation
        M = mu_0 * np.pi * (self.tx_radius * self.rx_radius)**2 / (2 * distance**3)
        M *= distance_factor * alignment_factor
        
        return M
        
    def coupling_coefficient(self, distance: float, alignment_offset: float = 0.0,
                           tx_inductance: float = 1e-6, rx_inductance: float = 1e-6) -> float:
        """Calculate coupling coefficient k"""
        M = self.mutual_inductance(distance, alignment_offset)
        k = M / np.sqrt(tx_inductance * rx_inductance)
        return min(k, 1.0)  # Coupling coefficient cannot exceed 1

class AdaptiveMatching:
    """Adaptive impedance matching network"""
    
    def __init__(self):
        # Variable capacitor values (in Farad)
        self.C1_range = (1e-12, 1e-9)  # 1pF to 1nF
        self.C2_range = (1e-12, 1e-9)
        
        # Current capacitor settings
        self.C1_current = 100e-12  # 100pF
        self.C2_current = 100e-12
        
        # Tuning parameters
        self.tuning_step = 1e-12   # 1pF steps
        self.convergence_threshold = 0.01
        
    def calculate_impedance_match(self, source_impedance: complex, 
                                 load_impedance: complex) -> Tuple[float, float]:
        """Calculate optimal matching network values"""
        # L-network matching
        # This is a simplified calculation - real implementation would be more complex
        
        Rs = source_impedance.real
        Xs = source_impedance.imag
        Rl = load_impedance.real
        Xl = load_impedance.imag
        
        if Rs > Rl:
            # Step-down network
            Q = np.sqrt(Rs / Rl - 1)
            C1_optimal = Q / (2 * np.pi * 13.56e6 * Rs)
            C2_optimal = 1 / (2 * np.pi * 13.56e6 * Q * Rl)
        else:
            # Step-up network
            Q = np.sqrt(Rl / Rs - 1)
            C1_optimal = 1 / (2 * np.pi * 13.56e6 * Q * Rs)
            C2_optimal = Q / (2 * np.pi * 13.56e6 * Rl)
            
        # Clamp to available range
        C1_optimal = np.clip(C1_optimal, *self.C1_range)
        C2_optimal = np.clip(C2_optimal, *self.C2_range)
        
        return C1_optimal, C2_optimal
        
    def hill_climbing_optimization(self, measure_efficiency_func, max_iterations: int = 50):
        """Use hill climbing to optimize matching network"""
        current_efficiency = measure_efficiency_func(self.C1_current, self.C2_current)
        best_efficiency = current_efficiency
        best_C1, best_C2 = self.C1_current, self.C2_current
        
        for iteration in range(max_iterations):
            # Try small changes in each direction
            candidates = [
                (self.C1_current + self.tuning_step, self.C2_current),
                (self.C1_current - self.tuning_step, self.C2_current),
                (self.C1_current, self.C2_current + self.tuning_step),
                (self.C1_current, self.C2_current - self.tuning_step)
            ]
            
            # Evaluate candidates
            for C1_test, C2_test in candidates:
                # Check bounds
                if (self.C1_range[0] <= C1_test <= self.C1_range[1] and 
                    self.C2_range[0] <= C2_test <= self.C2_range[1]):
                    
                    efficiency = measure_efficiency_func(C1_test, C2_test)
                    
                    if efficiency > best_efficiency + self.convergence_threshold:
                        best_efficiency = efficiency
                        best_C1, best_C2 = C1_test, C2_test
                        
            # Update current values if improvement found
            if (best_C1, best_C2) != (self.C1_current, self.C2_current):
                self.C1_current, self.C2_current = best_C1, best_C2
                logger.debug(f"Matching optimization: C1={self.C1_current*1e12:.1f}pF, "
                           f"C2={self.C2_current*1e12:.1f}pF, Eff={best_efficiency:.3f}")
            else:
                # No improvement, converged
                break
                
        return best_efficiency

class SafetyMonitor:
    """Safety monitoring system for wireless charging"""
    
    def __init__(self, params: ChargingParameters):
        self.params = params
        self.human_detection_enabled = True
        self.temperature_monitor_enabled = True
        self.sar_monitor_enabled = True  # Specific Absorption Rate
        
        # Safety thresholds
        self.max_temperature = 60.0  # °C
        self.max_sar = 2.0  # W/kg (FCC limit)
        self.min_object_distance = 0.5  # meters
        
        # Monitoring state
        self.safety_status = {
            'temperature_safe': True,
            'sar_safe': True,
            'human_proximity_safe': True,
            'overall_safe': True
        }
        
    def check_temperature(self, coil_temperature: float) -> bool:
        """Monitor coil temperature"""
        safe = coil_temperature < self.max_temperature
        self.safety_status['temperature_safe'] = safe
        
        if not safe:
            logger.warning(f"Temperature warning: {coil_temperature:.1f}°C exceeds limit")
            
        return safe
        
    def check_sar_levels(self, power_density: float, distance: float) -> bool:
        """Check SAR (Specific Absorption Rate) compliance"""
        # Simplified SAR calculation
        # Real implementation would use detailed field calculations
        
        estimated_sar = power_density / (distance**2 + 0.01)  # Add small offset to avoid division by zero
        safe = estimated_sar < self.max_sar
        self.safety_status['sar_safe'] = safe
        
        if not safe:
            logger.warning(f"SAR warning: {estimated_sar:.2f} W/kg exceeds limit")
            
        return safe
        
    def check_human_proximity(self, proximity_sensors: Dict[str, float]) -> bool:
        """Check for human presence using proximity sensors"""
        min_distance = min(proximity_sensors.values()) if proximity_sensors else float('inf')
        safe = min_distance > self.min_object_distance
        self.safety_status['human_proximity_safe'] = safe
        
        if not safe:
            logger.warning(f"Proximity warning: Object detected at {min_distance:.2f}m")
            
        return safe
        
    def update_overall_safety(self) -> bool:
        """Update overall safety status"""
        overall_safe = all(self.safety_status[key] for key in 
                          ['temperature_safe', 'sar_safe', 'human_proximity_safe'])
        self.safety_status['overall_safe'] = overall_safe
        return overall_safe

class WirelessChargingSystem:
    """Main wireless charging system controller"""
    
    def __init__(self, params: ChargingParameters):
        self.params = params
        self.state = ChargingState.IDLE
        
        # System components
        self.tx_circuit = ResonantCircuit(
            inductance=1e-6,      # 1µH
            capacitance=100e-12,  # 100pF
            resistance=0.1        # 0.1Ω
        )
        
        self.rx_circuit = ResonantCircuit(
            inductance=1e-6,      # 1µH
            capacitance=100e-12,  # 100pF
            resistance=0.1        # 0.1Ω
        )
        
        self.coupling_calc = CouplingCalculator(
            tx_coil_radius=0.1,   # 10cm radius
            rx_coil_radius=0.08   # 8cm radius
        )
        
        self.adaptive_matching = AdaptiveMatching()
        self.safety_monitor = SafetyMonitor(params)
        
        # Control variables
        self.current_power = 0.0
        self.target_power = 10.0  # Start with 10W
        self.power_ramp_rate = 1.0  # W/s
        
        # Measurements
        self.last_metrics = None
        self.charging_start_time = None
        self.total_energy_transferred = 0.0
        
        # Control thread
        self.control_thread = None
        self.running = False
        
        logger.info("Wireless charging system initialized")
        
    def start_charging_sequence(self, drone_position: np.ndarray, 
                               pad_position: np.ndarray) -> bool:
        """Start the charging sequence"""
        distance = np.linalg.norm(drone_position - pad_position)
        
        if distance > self.params.alignment_tolerance:
            logger.warning(f"Drone not aligned: distance = {distance:.3f}m")
            self.state = ChargingState.ALIGNMENT
            return False
            
        if not self.safety_monitor.update_overall_safety():
            logger.error("Safety check failed - cannot start charging")
            self.state = ChargingState.ERROR
            return False
            
        logger.info("Starting charging sequence")
        self.state = ChargingState.SEARCHING
        self.charging_start_time = time.time()
        
        # Start control thread
        self.running = True
        self.control_thread = threading.Thread(target=self._control_loop)
        self.control_thread.start()
        
        return True
        
    def stop_charging(self):
        """Stop the charging process"""
        logger.info("Stopping charging sequence")
        self.running = False
        self.current_power = 0.0
        self.state = ChargingState.IDLE
        
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1.0)
            
    def _control_loop(self):
        """Main control loop running in separate thread"""
        while self.running:
            try:
                # Update power transfer metrics
                self._update_metrics()
                
                # Safety checks
                if not self._safety_checks():
                    self.state = ChargingState.ERROR
                    break
                    
                # State machine
                if self.state == ChargingState.SEARCHING:
                    self._handle_searching_state()
                elif self.state == ChargingState.CHARGING:
                    self._handle_charging_state()
                elif self.state == ChargingState.COMPLETE:
                    break
                    
                time.sleep(0.1)  # 10 Hz control loop
                
            except Exception as e:
                logger.error(f"Control loop error: {e}")
                self.state = ChargingState.ERROR
                break
                
        self.current_power = 0.0
        logger.info("Control loop stopped")
        
    def _update_metrics(self):
        """Update power transfer metrics"""
        # Simulate measurements (in real system, these would come from sensors)
        distance = 0.1  # Assume 10cm distance
        alignment_offset = 0.01  # 1cm misalignment
        
        # Calculate coupling
        coupling_coeff = self.coupling_calc.coupling_coefficient(distance, alignment_offset)
        
        # Calculate power transfer
        source_voltage = np.sqrt(2 * self.current_power * self.tx_circuit.R)
        load_resistance = 50.0  # Assume 50Ω load
        
        power_load, power_total = self.tx_circuit.power_transfer(
            source_voltage, self.params.frequency, load_resistance)
        
        efficiency = power_load / max(power_total, 1e-6)
        
        self.last_metrics = PowerMetrics(
            transmitted_power=self.current_power,
            received_power=power_load,
            efficiency=efficiency,
            coupling_coefficient=coupling_coeff,
            load_resistance=load_resistance,
            resonant_frequency=self.tx_circuit.f_resonant,
            q_factor=self.tx_circuit.Q,
            timestamp=time.time()
        )
        
    def _safety_checks(self) -> bool:
        """Perform safety checks"""
        # Simulate sensor readings
        coil_temperature = 25.0 + self.current_power * 0.5  # Temperature rises with power
        power_density = self.current_power / (4 * np.pi * 0.1**2)  # W/m²
        proximity_sensors = {'north': 1.0, 'south': 1.0, 'east': 1.0, 'west': 1.0}
        
        temp_safe = self.safety_monitor.check_temperature(coil_temperature)
        sar_safe = self.safety_monitor.check_sar_levels(power_density, 0.1)
        proximity_safe = self.safety_monitor.check_human_proximity(proximity_sensors)
        
        return temp_safe and sar_safe and proximity_safe
        
    def _handle_searching_state(self):
        """Handle searching for optimal coupling"""
        if self.last_metrics and self.last_metrics.coupling_coefficient > 0.1:
            logger.info("Good coupling found - starting charging")
            self.state = ChargingState.CHARGING
            
            # Optimize matching network
            def efficiency_func(C1, C2):
                # Simulate efficiency measurement with new capacitor values
                return self.last_metrics.efficiency * (1 + 0.1 * np.random.randn())
                
            self.adaptive_matching.hill_climbing_optimization(efficiency_func)
        else:
            # Gradually increase power to search for coupling
            self.current_power = min(self.current_power + 0.1, 5.0)  # Max 5W for searching
            
    def _handle_charging_state(self):
        """Handle main charging state"""
        if self.last_metrics is None:
            return
            
        # Check if charging is complete (simplified - would check battery level in real system)
        charging_time = time.time() - self.charging_start_time
        if charging_time > 300:  # 5 minutes for demo
            logger.info("Charging complete")
            self.state = ChargingState.COMPLETE
            return
            
        # Power control based on efficiency
        if self.last_metrics.efficiency < self.params.efficiency_threshold:
            # Reduce power if efficiency is low
            self.target_power = max(self.target_power * 0.9, 1.0)
            logger.warning(f"Low efficiency ({self.last_metrics.efficiency:.2f}), "
                         f"reducing power to {self.target_power:.1f}W")
        else:
            # Gradually increase power if efficiency is good
            self.target_power = min(self.target_power + 0.5, self.params.max_power)
            
        # Ramp power towards target
        power_error = self.target_power - self.current_power
        power_change = np.sign(power_error) * min(abs(power_error), 
                                                 self.power_ramp_rate * 0.1)
        self.current_power += power_change
        
        # Update energy counter
        if self.last_metrics:
            self.total_energy_transferred += self.last_metrics.received_power * 0.1  # Joules
            
    def get_status(self) -> Dict:
        """Get current system status"""
        status = {
            'state': self.state.value,
            'current_power': self.current_power,
            'target_power': self.target_power,
            'total_energy': self.total_energy_transferred,
            'safety_status': self.safety_monitor.safety_status.copy(),
            'metrics': None
        }
        
        if self.last_metrics:
            status['metrics'] = {
                'transmitted_power': self.last_metrics.transmitted_power,
                'received_power': self.last_metrics.received_power,
                'efficiency': self.last_metrics.efficiency,
                'coupling_coefficient': self.last_metrics.coupling_coefficient,
                'resonant_frequency': self.last_metrics.resonant_frequency / 1e6  # MHz
            }
            
        if self.charging_start_time:
            status['charging_time'] = time.time() - self.charging_start_time
            
        return status
        
    def emergency_stop(self):
        """Emergency stop - immediately cut power"""
        logger.critical("EMERGENCY STOP activated")
        self.current_power = 0.0
        self.running = False
        self.state = ChargingState.ERROR

def main():
    """Test the wireless charging system"""
    # Initialize system
    params = ChargingParameters()
    charging_system = WirelessChargingSystem(params)
    
    # Simulate drone landing on charging pad
    drone_position = np.array([0.02, 0.01, 0.1])  # 2cm x offset, 1cm y offset, 10cm height
    pad_position = np.array([0.0, 0.0, 0.0])
    
    # Start charging
    if charging_system.start_charging_sequence(drone_position, pad_position):
        logger.info("Charging sequence started")
        
        # Monitor for 30 seconds
        for i in range(300):  # 30 seconds at 10Hz
            status = charging_system.get_status()
            
            if i % 50 == 0:  # Print every 5 seconds
                logger.info(f"Status: {status['state']}, "
                           f"Power: {status['current_power']:.1f}W, "
                           f"Energy: {status['total_energy']:.1f}J")
                
                if status['metrics']:
                    metrics = status['metrics']
                    logger.info(f"  Efficiency: {metrics['efficiency']:.1%}, "
                               f"Coupling: {metrics['coupling_coefficient']:.3f}")
                    
            if status['state'] in ['complete', 'error']:
                break
                
            time.sleep(0.1)
            
        charging_system.stop_charging()
    else:
        logger.error("Failed to start charging sequence")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()