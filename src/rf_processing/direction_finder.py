#!/usr/bin/env python3
"""
RF Direction Finding System for Autonomous Drone Landing
Author: Sumit Bahl (2022eeb1217)
Description: Advanced RF signal processing for precise direction finding
"""

import numpy as np
import scipy.signal as signal
from scipy.linalg import eigh
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AntennaConfig:
    """Configuration for antenna array"""
    positions: np.ndarray  # Antenna positions in 3D space
    frequency: float       # Operating frequency in Hz
    wavelength: float     # Wavelength in meters
    num_elements: int     # Number of antenna elements

@dataclass
class RFSignal:
    """RF signal measurements"""
    amplitude: np.ndarray    # Signal amplitudes
    phase: np.ndarray       # Signal phases
    frequency: float        # Signal frequency
    timestamp: float        # Measurement timestamp
    noise_level: float      # Estimated noise level

class MUSICAlgorithm:
    """MUSIC (Multiple Signal Classification) Algorithm Implementation"""
    
    def __init__(self, antenna_config: AntennaConfig):
        self.antenna_config = antenna_config
        self.steering_vectors = {}
        self.noise_subspace = None
        self.signal_subspace = None
        
    def compute_steering_vector(self, azimuth: float, elevation: float) -> np.ndarray:
        """Compute steering vector for given direction"""
        k = 2 * np.pi / self.antenna_config.wavelength  # Wave number
        
        # Direction cosines
        u = np.sin(elevation) * np.cos(azimuth)
        v = np.sin(elevation) * np.sin(azimuth)
        w = np.cos(elevation)
        direction = np.array([u, v, w])
        
        # Compute phase delays for each antenna
        delays = np.dot(self.antenna_config.positions, direction)
        steering_vector = np.exp(-1j * k * delays)
        
        return steering_vector
        
    def estimate_covariance_matrix(self, signals: np.ndarray) -> np.ndarray:
        """Estimate spatial covariance matrix from signal samples"""
        # signals: (num_antennas, num_samples)
        num_antennas, num_samples = signals.shape
        
        # Compute sample covariance matrix
        R = np.zeros((num_antennas, num_antennas), dtype=complex)
        for i in range(num_samples):
            x = signals[:, i].reshape(-1, 1)
            R += x @ x.conj().T
            
        R /= num_samples
        return R
        
    def eigenvalue_decomposition(self, covariance_matrix: np.ndarray, 
                                num_sources: int) -> Tuple[np.ndarray, np.ndarray]:
        """Perform eigenvalue decomposition to separate signal and noise subspaces"""
        eigenvals, eigenvecs = eigh(covariance_matrix)
        
        # Sort in descending order
        idx = np.argsort(eigenvals)[::-1]
        eigenvals = eigenvals[idx]
        eigenvecs = eigenvecs[:, idx]
        
        # Separate signal and noise subspaces
        signal_subspace = eigenvecs[:, :num_sources]
        noise_subspace = eigenvecs[:, num_sources:]
        
        self.signal_subspace = signal_subspace
        self.noise_subspace = noise_subspace
        
        return signal_subspace, noise_subspace
        
    def compute_music_spectrum(self, azimuth_range: np.ndarray, 
                              elevation_range: np.ndarray) -> np.ndarray:
        """Compute MUSIC spatial spectrum"""
        if self.noise_subspace is None:
            raise ValueError("Must run eigenvalue decomposition first")
            
        spectrum = np.zeros((len(elevation_range), len(azimuth_range)))
        
        for i, elevation in enumerate(elevation_range):
            for j, azimuth in enumerate(azimuth_range):
                # Compute steering vector for this direction
                a = self.compute_steering_vector(azimuth, elevation)
                
                # MUSIC spectrum calculation
                denominator = a.conj().T @ self.noise_subspace @ self.noise_subspace.conj().T @ a
                spectrum[i, j] = 1.0 / np.real(denominator)
                
        return spectrum
        
    def find_peaks(self, spectrum: np.ndarray, azimuth_range: np.ndarray,
                   elevation_range: np.ndarray, num_peaks: int = 1) -> List[Tuple[float, float]]:
        """Find peaks in MUSIC spectrum corresponding to signal directions"""
        # Find local maxima
        from scipy.ndimage import maximum_filter
        
        # Apply maximum filter to find local maxima
        local_maxima = maximum_filter(spectrum, size=3) == spectrum
        
        # Get coordinates of peaks
        peak_coords = np.where(local_maxima)
        peak_values = spectrum[peak_coords]
        
        # Sort by peak value and take top peaks
        sorted_indices = np.argsort(peak_values)[::-1]
        
        peaks = []
        for i in range(min(num_peaks, len(sorted_indices))):
            idx = sorted_indices[i]
            elev_idx, azim_idx = peak_coords[0][idx], peak_coords[1][idx]
            
            azimuth = azimuth_range[azim_idx]
            elevation = elevation_range[elev_idx]
            peaks.append((azimuth, elevation))
            
        return peaks

class AdaptiveBeamformer:
    """Adaptive beamforming for enhanced signal reception"""
    
    def __init__(self, antenna_config: AntennaConfig):
        self.antenna_config = antenna_config
        self.weights = np.ones(antenna_config.num_elements, dtype=complex)
        self.adaptation_rate = 0.01
        
    def lms_adaptation(self, signals: np.ndarray, desired_signal: np.ndarray) -> np.ndarray:
        """Least Mean Squares adaptive beamforming"""
        num_samples = signals.shape[1]
        output = np.zeros(num_samples, dtype=complex)
        
        for i in range(num_samples):
            x = signals[:, i]
            
            # Beamformer output
            y = np.dot(self.weights.conj(), x)
            output[i] = y
            
            # Error calculation
            error = desired_signal[i] - y
            
            # Weight update (LMS algorithm)
            self.weights += self.adaptation_rate * error.conj() * x
            
        return output
        
    def mvdr_beamforming(self, covariance_matrix: np.ndarray, 
                        steering_vector: np.ndarray) -> np.ndarray:
        """Minimum Variance Distortionless Response beamforming"""
        try:
            R_inv = np.linalg.inv(covariance_matrix)
            numerator = R_inv @ steering_vector
            denominator = steering_vector.conj().T @ R_inv @ steering_vector
            weights = numerator / denominator
            return weights
        except np.linalg.LinAlgError:
            logger.warning("Covariance matrix is singular, using identity")
            return np.ones(len(steering_vector)) / len(steering_vector)

class RFSignalProcessor:
    """Main RF signal processing class"""
    
    def __init__(self, antenna_config: AntennaConfig):
        self.antenna_config = antenna_config
        self.music_algorithm = MUSICAlgorithm(antenna_config)
        self.beamformer = AdaptiveBeamformer(antenna_config)
        
        # Calibration data
        self.calibration_matrix = np.eye(antenna_config.num_elements, dtype=complex)
        self.phase_offsets = np.zeros(antenna_config.num_elements)
        
        # Signal processing parameters
        self.window_size = 1024
        self.overlap = 0.5
        self.sampling_rate = 1e6  # 1 MHz
        
    def calibrate_system(self, calibration_signals: np.ndarray, 
                        known_directions: List[Tuple[float, float]]):
        """Calibrate the antenna array using known signal directions"""
        logger.info("Starting system calibration...")
        
        # Estimate phase offsets between antennas
        num_antennas = calibration_signals.shape[0]
        reference_antenna = 0
        
        for i in range(num_antennas):
            if i != reference_antenna:
                # Cross-correlation to find phase offset
                cross_corr = np.correlate(calibration_signals[reference_antenna], 
                                        calibration_signals[i], mode='full')
                delay_samples = np.argmax(np.abs(cross_corr)) - len(calibration_signals[i]) + 1
                phase_offset = 2 * np.pi * delay_samples / len(calibration_signals[i])
                self.phase_offsets[i] = phase_offset
                
        logger.info("Calibration complete")
        
    def preprocess_signals(self, raw_signals: np.ndarray) -> np.ndarray:
        """Preprocess raw RF signals"""
        # Apply calibration corrections
        corrected_signals = np.zeros_like(raw_signals, dtype=complex)
        
        for i in range(len(raw_signals)):
            # Phase correction
            phase_correction = np.exp(-1j * self.phase_offsets[i])
            corrected_signals[i] = raw_signals[i] * phase_correction
            
        # Apply windowing to reduce spectral leakage
        window = signal.hann(corrected_signals.shape[1])
        windowed_signals = corrected_signals * window
        
        # Bandpass filtering (if needed)
        # This would filter around the expected RF frequency
        
        return windowed_signals
        
    def estimate_direction(self, rf_signals: np.ndarray, 
                          num_sources: int = 1) -> List[Tuple[float, float, float]]:
        """Estimate direction of RF sources using MUSIC algorithm"""
        
        # Preprocess signals
        processed_signals = self.preprocess_signals(rf_signals)
        
        # Estimate covariance matrix
        covariance_matrix = self.music_algorithm.estimate_covariance_matrix(processed_signals)
        
        # Eigenvalue decomposition
        signal_subspace, noise_subspace = self.music_algorithm.eigenvalue_decomposition(
            covariance_matrix, num_sources)
        
        # Define search grid
        azimuth_range = np.linspace(-np.pi, np.pi, 180)  # -180° to 180°
        elevation_range = np.linspace(0, np.pi/2, 90)    # 0° to 90°
        
        # Compute MUSIC spectrum
        spectrum = self.music_algorithm.compute_music_spectrum(azimuth_range, elevation_range)
        
        # Find peaks
        peaks = self.music_algorithm.find_peaks(spectrum, azimuth_range, 
                                               elevation_range, num_sources)
        
        # Convert to degrees and add confidence scores
        results = []
        for azimuth, elevation in peaks:
            # Calculate confidence based on peak sharpness
            confidence = self.calculate_confidence(spectrum, azimuth_range, 
                                                 elevation_range, azimuth, elevation)
            results.append((np.degrees(azimuth), np.degrees(elevation), confidence))
            
        return results
        
    def calculate_confidence(self, spectrum: np.ndarray, azimuth_range: np.ndarray,
                           elevation_range: np.ndarray, peak_azimuth: float, 
                           peak_elevation: float) -> float:
        """Calculate confidence score for direction estimate"""
        # Find indices corresponding to peak
        azim_idx = np.argmin(np.abs(azimuth_range - peak_azimuth))
        elev_idx = np.argmin(np.abs(elevation_range - peak_elevation))
        
        peak_value = spectrum[elev_idx, azim_idx]
        
        # Calculate noise floor (average of spectrum excluding peak region)
        mask = np.ones_like(spectrum, dtype=bool)
        mask[elev_idx-2:elev_idx+3, azim_idx-2:azim_idx+3] = False
        noise_floor = np.mean(spectrum[mask])
        
        # Signal-to-noise ratio as confidence measure
        snr = peak_value / noise_floor
        confidence = min(1.0, snr / 100.0)  # Normalize to 0-1 range
        
        return confidence
        
    def triangulate_position(self, direction_measurements: List[dict]) -> np.ndarray:
        """Triangulate source position from multiple direction measurements"""
        if len(direction_measurements) < 2:
            raise ValueError("Need at least 2 direction measurements for triangulation")
            
        # Set up least squares problem
        A = []
        b = []
        
        for measurement in direction_measurements:
            azimuth = np.radians(measurement['azimuth'])
            drone_pos = measurement['drone_position']
            
            # Convert to line equation in 2D (assuming ground-level source)
            # Line: ax + by + c = 0
            a = -np.sin(azimuth)
            b = np.cos(azimuth)
            c = np.sin(azimuth) * drone_pos[0] - np.cos(azimuth) * drone_pos[1]
            
            A.append([a, b])
            b.append(-c)
            
        A = np.array(A)
        b = np.array(b)
        
        # Solve least squares problem
        try:
            position_2d = np.linalg.lstsq(A, b, rcond=None)[0]
            position_3d = np.array([position_2d[0], position_2d[1], 0.0])
            return position_3d
        except np.linalg.LinAlgError:
            logger.error("Failed to triangulate position")
            return np.array([0.0, 0.0, 0.0])
            
    def generate_synthetic_signals(self, source_directions: List[Tuple[float, float]], 
                                  signal_powers: List[float], 
                                  noise_power: float = 0.1) -> np.ndarray:
        """Generate synthetic signals for testing (simulation purposes)"""
        num_samples = self.window_size
        signals = np.zeros((self.antenna_config.num_elements, num_samples), dtype=complex)
        
        # Add signals from each source
        for direction, power in zip(source_directions, signal_powers):
            azimuth, elevation = direction
            
            # Generate steering vector
            steering_vector = self.music_algorithm.compute_steering_vector(
                np.radians(azimuth), np.radians(elevation))
            
            # Generate random signal
            source_signal = np.sqrt(power) * (np.random.randn(num_samples) + 
                                            1j * np.random.randn(num_samples))
            
            # Apply steering vector to create spatial signature
            for i in range(self.antenna_config.num_elements):
                signals[i] += steering_vector[i] * source_signal
                
        # Add noise
        noise = np.sqrt(noise_power/2) * (np.random.randn(*signals.shape) + 
                                        1j * np.random.randn(*signals.shape))
        signals += noise
        
        return signals
        
    def plot_music_spectrum(self, spectrum: np.ndarray, azimuth_range: np.ndarray,
                           elevation_range: np.ndarray, title: str = "MUSIC Spectrum"):
        """Plot MUSIC spectrum for visualization"""
        plt.figure(figsize=(10, 8))
        
        # Convert to dB scale
        spectrum_db = 10 * np.log10(spectrum / np.max(spectrum))
        
        # Create meshgrid for plotting
        Az, El = np.meshgrid(np.degrees(azimuth_range), np.degrees(elevation_range))
        
        # Contour plot
        levels = np.linspace(-20, 0, 21)  # -20 dB to 0 dB
        cs = plt.contourf(Az, El, spectrum_db, levels=levels, cmap='jet')
        plt.colorbar(cs, label='Normalized Power (dB)')
        
        plt.xlabel('Azimuth (degrees)')
        plt.ylabel('Elevation (degrees)')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()

def main():
    """Example usage and testing"""
    # Define antenna array configuration
    # 4-element uniform linear array
    positions = np.array([
        [-0.075, 0, 0],   # Antenna 1
        [-0.025, 0, 0],   # Antenna 2
        [0.025, 0, 0],    # Antenna 3
        [0.075, 0, 0]     # Antenna 4
    ])
    
    frequency = 2.4e9  # 2.4 GHz
    wavelength = 3e8 / frequency
    
    antenna_config = AntennaConfig(
        positions=positions,
        frequency=frequency,
        wavelength=wavelength,
        num_elements=4
    )
    
    # Initialize RF processor
    rf_processor = RFSignalProcessor(antenna_config)
    
    # Test with synthetic signals
    logger.info("Testing with synthetic signals...")
    
    # Simulate two RF sources
    source_directions = [(30.0, 45.0), (-45.0, 30.0)]  # (azimuth, elevation) in degrees
    signal_powers = [1.0, 0.8]
    
    # Generate synthetic signals
    synthetic_signals = rf_processor.generate_synthetic_signals(
        source_directions, signal_powers, noise_power=0.1)
    
    # Estimate directions
    estimated_directions = rf_processor.estimate_direction(synthetic_signals, num_sources=2)
    
    logger.info("Synthetic source directions:")
    for i, (az, el) in enumerate(source_directions):
        logger.info(f"  Source {i+1}: Azimuth={az:.1f}°, Elevation={el:.1f}°")
        
    logger.info("Estimated directions:")
    for i, (az, el, conf) in enumerate(estimated_directions):
        logger.info(f"  Estimate {i+1}: Azimuth={az:.1f}°, Elevation={el:.1f}°, "
                   f"Confidence={conf:.3f}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()