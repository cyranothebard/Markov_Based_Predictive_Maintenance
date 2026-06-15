"""
Setup script for Predictive Maintenance Decision Intelligence.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="predictive-maintenance-decision-intelligence",
    version="0.1.0",
    author="Brandon Lewis",
    description="BridgeOps Intelligence Layer for asset health modeling and maintenance recommendations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/cyranothebard/predictive-maintenance-decision-intelligence",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.20.0",
        "scikit-learn>=1.0.0",
        "hmmlearn>=0.2.7",
        "streamlit>=1.27.0",
        "plotly>=5.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
    },
)
