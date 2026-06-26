from setuptools import setup, find_packages

setup(
    name="pinns_rp",
    version="0.1.0",
    packages=find_packages(where="."),
    install_requires=[
        "numpy>=2.0.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "torch",
    ],
)
