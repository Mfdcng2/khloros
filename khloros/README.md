# khloros

**khloros** is a Python toolkit for working with Google Earth Engine time-series data: loading, cleaning, interpolation, smoothing, trend analysis, and visualization of image collections.

## Features

- Initialize Google Earth Engine with your GCP project
- Extract ROI from KMZ files
- Load and filter Earth Engine collections
- Clean, interpolate, deseasonalize, and smooth time series
- Perform trend analysis (Theil-Sen, Mann-Kendall)
- Compute relative EVI change
- Interactive color maps with `geemap`
- Export processed images to Earth Engine assets
- Utilities for climate data, cross-correlation, and more

## Installation

### Prerequisites

- Python 3.7 or higher

- Google Earth Engine account and

- `pip` for Python package installation

- **On macOS:** If you encounter SSL/certificate errors, run the certificates installer:

  ```bash
  /Applications/Python\ 3.12/Install\ certificates.command
  ```

- Python 3.7 or higher

- Google Earth Engine account and&#x20;

- `pip` for Python package installation

### 1. Build the wheel (if you have source)

If you have cloned the repository and want to build the wheel locally:

```bash
# From the project root (where pyproject.toml lives)
# Install the build tool if not already installed
python -m pip install --upgrade build

# Build only the wheel
python -m build --wheel --outdir dist
```

This will produce a file like:

```
dist/khloros-0.1.0-py3-none-any.whl
```

### 2. Install from the wheel

Once you have the wheel (locally or downloaded), install it with:

```bash
pip install dist/khloros-0.1.0-py3-none-any.whl
```

Or, for ongoing development (editable mode):

```bash
pip install -e .
```

## Quickstart

```python
import khloros

# 1. Authenticate and initialize Earth Engine
khloros.initialise_ee("your-gcp-project-id")

# 2. Extract a region of interest from a KMZ file
roi = khloros.get_roi_from_kmz("data/region.kmz")

# 3. Load an ImageCollection (e.g., MODIS EVI)
collection = khloros.get_collection(
    collection_name="MODIS/061/MOD13Q1",
    roi=roi,
    start_date="2020-01-01",
    end_date="2020-12-31",
    band="EVI"
)

# 4. Run the full processing pipeline
change_all, change_significant, final_series = khloros.processing_pipeline(
    image_collection=collection,
    roi=roi,
    band_name="EVI"
)

# 5. Visualize change on an interactive map
m = khloros.colour_map(change_all, roi, min=-50, max=50, band="EVI")
m  # Displays in a Jupyter notebook or opens in a browser
```

## Notebooks

- [Tutorial Notebook](khloros.ipynb)


## Using in Jupyter Notebook in VSCode

If you are working in a Jupyter Notebook within VSCode, Earth Engine authentication must be run in a notebook cell. Execute:

```python
!earthengine authenticate
```

This will prompt you to follow a URL, authorize access, and paste back an authorization code. Once authenticated, you can initialize Earth Engine as usual:

```python
import khloros
khloros.initialise_ee("your-gcp-project-id")
```

## Documentation

Full documentation is available but must build locally

```bash
# From the project root
python -m sphinx -b html docs docs/_build/html
open docs/_build/html/index.html
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

