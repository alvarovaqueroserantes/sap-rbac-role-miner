from __future__ import annotations

from setuptools import Extension, setup

import numpy
from Cython.Build import cythonize


extensions = [
    Extension(
        name="src.f2_analyzer.process_miner_core",
        sources=["src/f2_analyzer/process_miner_core.pyx"],
        include_dirs=[numpy.get_include()],
    )
]


setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "initializedcheck": False,
            "cdivision": True,
        },
    )
)
