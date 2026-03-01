from setuptools import setup, find_packages

setup(
    name="drl_cloudscheduler",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "stable-baselines3>=2.0.0",
    ],
    python_requires=">=3.9",
)
