import ee
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import CRS, Transformer
from scipy.stats import kendalltau
import folium
from folium import GeoJson
from shapely.geometry import box, mapping
import branca.colormap as cm

# Function to Initialise Earth Engine
def initialise_ee(project: str):
    """
    Initialise Earth Engine with your Google Cloud project ID.

    Parameters:
        project (str): The Earth Engine project ID. If None, returns an error message.
    """
    # Check if project is provided
    if project is None:
        raise ValueError("Project ID is required to initialise Earth Engine.")
    if not isinstance(project,str):
        raise TypeError("Project ID must be a string.")
    # Initialise Earth Engine and handle authentication
    print("Initialising Earth Engine...")
    try:
        ee.Initialize(project=project)
    except Exception as e:
        ee.Authenticate()
        ee.Initialize(project=project)
    print("Earth Engine initialised successfully.")

def get_roi_geometry(roi: str) -> ee.Geometry:
    """ Given a region of interest (country name), get the geometry for that region
        from the 'USDOS/LSIB_SIMPLE/2017' dataset.

    Parameters:
        roi (str): Name of the region of interest as in the list 
                    of possible regions from 'USDOS/LSIB_SIMPLE/2017'.

    Returns:
        geometry (ee.Geometry): Earth engine geometry of the region of interest (roi).
    """
    countries = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
    roi_geometry = countries.filter(ee.Filter.eq('country_na', roi)).geometry()

    return roi_geometry

def get_modis_data(roi_geometry: ee.Geometry, start_date: str, end_date: str, modis_collection="MODIS/061/MOD13Q1" ,modis_band='EVI') -> ee.ImageCollection:
    """
    Load MODIS data for a given subtile and date range. By default it loads EVI from MOD13Q1 collection.

    Parameters:
        roi_geometry (ee.Geometry): Subtile geometry in SR-ORG:6974 projection
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        modis_collection (str): MODIS collection ID (default is MOD13Q1)
        modis_band (str): Band name in the MODIS dataset to load (default is 'EVI')

    Returns:
        ee.ImageCollection: MODIS EVI ImageCollection
    """

    # Load MODIS EVI
    modis_evi = ee.ImageCollection(modis_collection) \
         .filterDate(start_date, end_date) \
         .filterBounds(roi_geometry) \
         .select(modis_band)
    
    return modis_evi

def clean_modis(modis_evi, threshold=0.293):
    """
    Filters the MODIS EVI ImageCollection by masking out pixels with less than threshold_fraction valid data.

    Parameters:
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        threshold_fraction (float): Fraction of valid observations required (default ~29.3%)

    Returns:
        ee.ImageCollection: Masked MODIS EVI ImageCollection
    """
    # Count total number of images
    n_images = modis_evi.size()

    # Count valid observations per pixel
    valid_counts = modis_evi.map(lambda img: img.mask()).sum()

    # Compute threshold (29.3%)
    n_threshold = ee.Number(n_images).multiply(threshold)

    # Create a valid-data mask
    valid_mask = valid_counts.gte(n_threshold)

    # Apply valid_mask to each image in collection
    def apply_mask(image):
        return image.updateMask(valid_mask)

    filtered_collection = modis_evi.map(apply_mask)

    return filtered_collection

def get_modis_scale(modis_evi, show_scale=False):
    """
    Get the scale of the MODIS EVI dataset.

    Parameters:
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        show_scale (bool): Whether to print the scale (default is False)

    Returns:
        int: Scale of the dataset in meters
    """
    # Get the scale of the first image in the collection (assumes all images have the same scale)
    scale = modis_evi.first().projection().nominalScale().getInfo()

    # Print the scale
    if show_scale:
        print('Scale of Modis dataset', scale, 'meters')

    return scale

import ee

def get_subtiles(roi: ee.Geometry, tile_grid_size: int = 2):
    """
    Subdivide a region of interest in subtiles arranged in a grid.

    Parameters:
        roi (ee.Geometry): Geometry of the region of interest (ROI) in SR-ORG:6974 projection
        tile_grid_size (int): Number of rows/columns in the grid (default 2 => 2x2 = 4 subtiles)

    Returns:
        List[ee.Geometry.Rectangle]: List of subtiles as EE geometries
    """
    # Get bounding box coordinates
    bounds = roi.bounds()
    coords = ee.List(ee.List(bounds.coordinates().get(0)))
    
    # Extract min/max coordinates
    xmin = ee.Number(ee.List(coords.get(0)).get(0))
    ymin = ee.Number(ee.List(coords.get(0)).get(1))
    xmax = ee.Number(ee.List(coords.get(2)).get(0))
    ymax = ee.Number(ee.List(coords.get(2)).get(1))

    # Calculate tile width and height
    dx = xmax.subtract(xmin).divide(tile_grid_size)
    dy = ymax.subtract(ymin).divide(tile_grid_size)

    # Generate tiles
    subtiles = []
    for i in range(tile_grid_size):
        for j in range(tile_grid_size):
            x0 = xmin.add(dx.multiply(i))
            y0 = ymin.add(dy.multiply(j))
            x1 = x0.add(dx)
            y1 = y0.add(dy)
            tile = ee.Geometry.Rectangle([x0, y0, x1, y1], proj='SR-ORG:6974')
            subtiles.append(tile)

    return subtiles

def remove_seasonality(subtile, modis_evi, scale=250):
    """
    Remove seasonality from MODIS EVI data within one or more subtiles.

    Parameters:
        subtile (ee.Geometry): Geometry of the subtile region
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        scale (int or float): Resolution in meters (default is 250)

    Returns:
        pd.DataFrame: DataFrame with lat/lon, date, EVI, and deseasonalized EVI
    """

    def get_evi_for_subtile(geom, modis_evi, scale=scale):
        try:
            region_data = modis_evi.getRegion(geom, scale=scale).getInfo()
        except Exception as e:
            print(f"Error retrieving region data: {e}")
            return pd.DataFrame()

        if not region_data or len(region_data) < 2:
            return pd.DataFrame()
        
        header = region_data[0]
        rows = region_data[1:]

        df = pd.DataFrame(rows, columns=header)

        df['date'] = pd.to_datetime(df['time'], unit='ms', errors='coerce')
        df['EVI'] = pd.to_numeric(df['EVI'], errors='coerce')

        df = df.dropna(subset=['date', 'EVI'])

        return df[['longitude', 'latitude', 'date', 'EVI']]
    
    # Normalize `subtile` input
    geometry_list = []

    if isinstance(subtile, ee.Geometry):
        geometry_list = [subtile]

    elif isinstance(subtile, ee.List):
        try:
            # Convert to client-side list of geometries
            geometry_list = [ee.Geometry(g) for g in subtile.getInfo()]
        except Exception as e:
            print(f"Error converting ee.List to Python list: {e}")
            return pd.DataFrame()

    elif isinstance(subtile, list):
        if all(isinstance(g, ee.Geometry) for g in subtile):
            geometry_list = subtile
        else:
            print("Provided list is not all ee.Geometry objects.")
            return pd.DataFrame()
    else:
        print("Unsupported subtile input type.")
        return pd.DataFrame()

    # Collect data from all subtiles
    all_dfs = []
    for geom in geometry_list:
        df = get_evi_for_subtile(geom, modis_evi, scale)
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        print("No valid EVI data found.")
        return pd.DataFrame()

    df = pd.concat(all_dfs).reset_index(drop=True)

    # Add pixel identifier based on lat/lon
    df['pixel_id'] = df.groupby(['latitude', 'longitude'], sort=False).ngroup()

    # Deseasonalize per pixel
    results = []
    for pixel_id, group in df.groupby('pixel_id'):
        if len(group) >= 24:
            group = group.sort_values('date')
            try:
                decomposition = seasonal_decompose(
                    group['EVI'], model='additive', period=23, extrapolate_trend='freq'
                )
                group['deseasonalized_EVI'] = decomposition.trend + decomposition.resid
                results.append(group)
            except Exception as e:
                print(f"Decomposition failed for pixel {pixel_id}: {e}")
                continue

    if results:
        return pd.concat(results).reset_index(drop=True)

    