#!/usr/bin/env python3
"""
Setup script for Autonomous Drone Landing System
Author: Sumit Bahl (2022eeb1217)
"""

from setuptools import setup, find_packages
import os

# Read README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="autonomous-drone-landing",
    version="2.0.0",
    author="Sumit Bahl",
    author_email="sumit.bahl@example.com",
    description="Autonomous Drone Landing on RF Charging Pad using Direction Finding",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/sumitbahl/autonomous-drone-landing",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: System :: Hardware :: Hardware Drivers",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "pytest-cov>=2.12.0",
            "black>=21.0.0",
            "flake8>=3.9.0",
            "pylint>=2.9.0",
        ],
        "docs": [
            "sphinx>=4.0.0",
            "sphinx-rtd-theme>=0.5.0",
        ],
        "hardware": [
            "RPi.GPIO>=0.7.0",
            "spidev>=3.5",
            "smbus>=1.1",
            "adafruit-circuitpython-motor>=3.3.0",
            "adafruit-circuitpython-bno055>=5.0.0",
        ],
        "simulation": [
            "gym>=0.18.0",
            "stable-baselines3>=1.2.0",
            "airsim>=1.6.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "drone-landing=flight_control.autonomous_landing_controller:main",
            "rf-direction-finder=rf_processing.direction_finder:main",
            "vision-detector=computer_vision.vision_system:main",
            "charging-system=charging_system.wireless_charger:main",
            "landing-simulation=simulation.landing_simulation:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.json", "*.xml", "*.txt"],
    },
    project_urls={
        "Bug Reports": "https://github.com/sumitbahl/autonomous-drone-landing/issues",
        "Source": "https://github.com/sumitbahl/autonomous-drone-landing",
        "Documentation": "https://autonomous-drone-landing.readthedocs.io/",
    },
)