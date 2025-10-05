from setuptools import setup, find_packages

setup(
    name="yoho",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "librosa>=0.9.0",
        "tqdm>=4.64.0",
        "PyYAML>=6.0"
    ],
    python_requires=">=3.7",
    author="Arman Rostami",
    description="You Only Hear Once - Real-time audio event detection",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    keywords="audio event detection yolo real-time machine-learning yoho",
)