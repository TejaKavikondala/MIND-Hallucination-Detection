from setuptools import setup, find_packages

setup(
    name="mind-hallucination-detection",
    version="1.0.0",
    description="MIND: Unsupervised Real-Time Hallucination Detection via LLM Internal States",
    author="Teja Kavikondala, Leela Arun Kumar Yalamati",
    author_email="",
    url="https://github.com/TejaKavikondala/MIND-Hallucination-Detection",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy==1.25.2",
        "pandas==2.0.3",
        "scikit_learn==1.3.0",
        "spacy==3.6.1",
        "torch==2.0.1",
        "tqdm==4.66.1",
        "transformers==4.31.0",
        "scipy==1.11.2",
        "openpyxl==3.1.2",
        "pyyaml==6.0.1",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
