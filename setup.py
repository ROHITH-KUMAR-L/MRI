"""
Setup script for the Alzheimer's Disease Classification project.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = ""
if readme_path.exists():
    long_description = readme_path.read_text()

setup(
    name="alzheimer-eeg-classification",
    version="1.0.0",
    description="Deep learning framework for Alzheimer's Disease classification from resting-state EEG",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Alzheimer's Research Team",
    author_email="research@example.com",
    url="https://github.com/username/alzheimer-eeg-classification",
    license="MIT",
    packages=find_packages(exclude=["notebooks", "scripts", "app"]),
    install_requires=[
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "timm>=1.0.0",
        "mne>=1.12.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.5.0",
        "matplotlib>=3.9.0",
        "seaborn>=0.13.0",
        "Pillow>=10.0.0",
        "PyWavelets>=1.8.0",
        "opencv-python>=4.10.0",
        "tqdm>=4.67.0",
        "streamlit>=1.40.0",
        "grad-cam>=1.5.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.27.0",
        ],
    },
    python_requires=">=3.10",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="alzheimer eeg deep-learning classification efficientnet transformer",
)
