import re
from pathlib import Path

from setuptools import setup, find_packages

here = Path(__file__).parent
version = re.search(r'^__version__ = "(.+)"$', (here / "src/aware/__init__.py").read_text(), re.M).group(1)

setup(
    name="aware",
    version=version,
    description="AWARE: audio watermarking with adversarial resistance to edits",
    long_description=(here / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="DeepMark Inc.",
    license="MIT",
    license_files=["LICENSE"],
    url="https://github.com/deepmark/aware",
    project_urls={
        "Paper": "https://arxiv.org/abs/2510.17512",
        "Issues": "https://github.com/deepmark/aware/issues",
    },
    keywords=["audio", "watermarking", "speech", "adversarial"],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Multimedia :: Sound/Audio",
        "Topic :: Scientific/Engineering",
    ],
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"aware": ["cards/*.yaml"]},
    python_requires=">=3.9,<3.13",
    extras_require={"anni": ["deepmark-anni>=0.1.1,<0.2"]},
    install_requires=[
        "torch==2.8.0; python_version < '3.10'",
        "torch==2.14.1; python_version >= '3.10'",
        "torchaudio==2.8.0; python_version < '3.10'",
        "torchaudio==2.11.0; python_version >= '3.10'",
        "numpy==1.26.4",
        "librosa==0.11.0",
        "setuptools<82",  # webrtcvad 2.0.10 imports pkg_resources, removed in setuptools 82
        "soundfile==0.13.1; python_version < '3.10'",
        "soundfile==0.14.0; python_version >= '3.10'",
        "pydantic==2.13.5; python_version < '3.10'",
        "pydantic==2.14.1; python_version >= '3.10'",
        "matplotlib==3.9.4; python_version < '3.10'",
        "matplotlib==3.10.9; python_version >= '3.10'",
        "scikit-learn==1.6.1; python_version < '3.10'",
        "scikit-learn==1.7.2; python_version >= '3.10'",
        "numba==0.60.0; python_version < '3.10'",
        "numba==0.68.0; python_version >= '3.10'",
        "resampy==0.4.3",
        "tqdm==4.70.1",
        "pesq==0.0.4",
        "pyyaml==6.0.3",
        "pystoi==0.4.1",
        "webrtcvad==2.0.10"
    ]
)
