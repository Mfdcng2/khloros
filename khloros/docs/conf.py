import os
import sys
sys.path.insert(0, os.path.abspath('../src'))

project = 'khloros'
author = 'Francisca Gomes'
release = '0.1.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx_autodoc_typehints',
    'sphinx.ext.viewcode',
]

# Tell Napoleon to parse only Google-style docstrings:
napoleon_google_docstring = True
napoleon_numpy_docstring  = False
napoleon_include_init_with_doc = False

# MOCK imports so autodoc can import your module without EE installed
autodoc_mock_imports = [
    'ee',
    'geemap',
    'geopandas',
    'zipfile',
    'pandas',
    'matplotlib',
    'numpy',
]

templates_path = ['_templates']
exclude_patterns = []

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

