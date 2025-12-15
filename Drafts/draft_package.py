import ee
from statsmodels.tsa.seasonal import seasonal_decompose
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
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
    Initialise Earth Engine with the given project.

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

def get_modis_tile(h: int, v: int) -> ee.Geometry :
    """
    Get the Earth Engine geometry for a MODIS tile for a given h and v tile numbers.
    
    Parameters:
    h (int): The horizontal tile number.
    v (int): The vertical tile number.

    Returns:
    ee.Geometry.Rectangle: The geometry of the MODIS tile.
    """
    # MODIS tile size in meters (each tile is 10° x 10°, approx 1200x1200 km)
    tile_size = 1111950  # meters
    x_min = (h - 18) * tile_size
    y_max = (9 - v) * tile_size
    x_max = x_min + tile_size
    y_min = y_max - tile_size
    tile = ee.Geometry.Rectangle([x_min, y_min, x_max, y_max], proj='SR-ORG:6974', geodesic=False)
    return tile

def get_sinu_tile_bounds() -> dict:
    """
    Generates a dictionary of min/max lat/lon values per MODIS sinusoidal tile.
    
    Returns:
        dict: {
            'hXXvYY': {
                'min_lat': float,
                'max_lat': float,
                'min_lon': float,
                'max_lon': float
            },
            ...
        }
    """
    tile_bounds = {}
    
    # Constants based on MODIS sinusoidal grid
    tot_horizontal = 36
    tot_vertical = 18
    tile_size = 1111950.0  # tile size in meters (approx. 10° x 10°)
    radius = 6371007.181  # Radius of the Earth used in the sinusoidal projection
    deg_rad = 180.0 / math.pi

    for h in range(tot_horizontal):
        for v in range(tot_vertical):
            tile_id = f"h{h:02d}v{v:02d}"

            # Upper-left corner of tile in sinusoidal projection (meters)
            x_min = (h - 18) * tile_size
            y_max = (9 - v) * tile_size

            x_max = x_min + tile_size
            y_min = y_max - tile_size

            # Approximate lat/lon corners from sinusoidal projection
            def sinusoidal_to_latlon(x, y):
                lat = y / radius * deg_rad
                lon = x / (radius * math.cos(lat * math.pi / 180.0)) * deg_rad
                return lat, lon

            corners = [
                sinusoidal_to_latlon(x_min, y_min),
                sinusoidal_to_latlon(x_min, y_max),
                sinusoidal_to_latlon(x_max, y_min),
                sinusoidal_to_latlon(x_max, y_max)
            ]

            lats = [lat for lat, lon in corners]
            lons = [lon for lat, lon in corners]

            tile_bounds[tile_id] = {
                'min_lat': min(lats),
                'max_lat': max(lats),
                'min_lon': min(lons),
                'max_lon': max(lons)
            }

    return tile_bounds

def get_roi_geometry(roi: str) -> ee.Geometry:
    """ Given a region of interest, get the geometry of that region

    Parameters:
        roi (str): Name of the region of interest as in the list 
                    of possible regions from 'USDOS/LSIB_SIMPLE/2017'

    Returns:
        geometry (ee.Geometry): Earth engine geometry of the region of interest
    """
    countries = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
    geometry = countries.filter(ee.Filter.eq('country_na', roi)).geometry()

    return geometry

def get_intersecting_tiles(roi: str):
    """
    Checks which MODIS sinusoidal tiles intersect with the given a region of interest.

    Parameters:
        roi (str): Name of the region of interest (i.e. country).

    Returns:
        tile_geoms (list): List of geometries of sinusoidal tiles intersecting 
                            with the region of interest.
    """
    # Get the boundaries of the sinusoidal tiles
    tile_bounds = get_sinu_tile_bounds()

    # Get geometry of the region of interest (roi)
    geometry = get_roi_geometry(roi)

    # Get the bounding box of the geometry
    coords = geometry.bounds().coordinates().get(0).getInfo()
    lons = [pt[0] for pt in coords]
    lats = [pt[1] for pt in coords]

    geom_min_lon = min(lons)
    geom_max_lon = max(lons)
    geom_min_lat = min(lats)
    geom_max_lat = max(lats)

    potential_intersecting_tiles = []

    for tile_id, bounds in tile_bounds.items():
        h = int(tile_id[1:3])
        v = int(tile_id[4:6])

        # Check if bounding boxes overlap
        if not (
            geom_max_lon < bounds['min_lon'] or
            geom_min_lon > bounds['max_lon'] or
            geom_max_lat < bounds['min_lat'] or
            geom_min_lat > bounds['max_lat']
        ):
            potential_intersecting_tiles.append((h, v))

    intersecting_tiles = []
    for hv_tupls in potential_intersecting_tiles:
        # Verofy found tiles intersect with the roi geometry
        h, v = hv_tupls
        tile_geom = get_modis_tile(h, v)
        if tile_geom.intersects(geometry,ee.ErrorMargin(1000)).getInfo():
            intersecting_tiles.append((h, v))

    tile_geoms = []

    for i in range(len(intersecting_tiles)):
        tile_geoms.append(get_modis_tile(intersecting_tiles[i][0],intersecting_tiles[i][1]))

    return intersecting_tiles, tile_geoms

def get_modis_subtiles(h: int, v: int, tile_grid_size=2) -> list :
    """
    Subdivide a MODIS tile into smaller subtiles arranged in a grid.

    Parameters:
        h (int): MODIS horizontal tile index
        v (int): MODIS vertical tile index
        tile_grid_size (int): Number of rows/columns in the grid (default 2 => 2x2 = 4 subtiles)

    Returns:
        List[ee.Geometry.Rectangle]: List of subtiles as EE geometries
    """
    tile_size = 1111950  # MODIS tile size in meters
    grid_size = max(1, tile_grid_size) 

    dx = tile_size / grid_size
    dy = tile_size / grid_size

    x_min = (h - 18) * tile_size
    y_max = (9 - v) * tile_size

    subtiles = [
        ee.Geometry.Rectangle(
            coords=[
                x_min + col * dx,
                y_max - (row + 1) * dy,
                x_min + (col + 1) * dx,
                y_max - row * dy
            ],
            proj='SR-ORG:6974',
            geodesic=False
        )
        for row in range(grid_size)
        for col in range(grid_size)
    ]

    total = grid_size ** 2
    print(f"Created {grid_size}x{grid_size} grid ({total} subtiles)")
    print(f"Each subtile is ~{100 / total:.4f}% of the main tile")

    return subtiles

def get_modis_data(subtile, start_date, end_date, modis_collection="MODIS/061/MOD13Q1",modis_evi_band='EVI'):
    """
    Load MODIS data for a given subtile and date range. By default it loads EVI from MOD13Q1 collection.

    Parameters:
        subtile (ee.Geometry.Rectangle): Subtile geometry in SR-ORG:6974 projection
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
        modis_collection (str): MODIS collection ID (default is MOD13Q1)
        modis_evi_band (str): EVI band name in the MODIS dataset (default is 'EVI')

    Returns:
        ee.ImageCollection: MODIS EVI ImageCollection
    """

    # Load MODIS EVI
    modis_evi = ee.ImageCollection(modis_collection) \
         .filterDate(start_date, end_date) \
         .filterBounds(subtile) \
         .select(modis_evi_band)
    
    return modis_evi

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

def generate_pixel_geometries(subtile, scale=250):
    """
    Given a subtile geometry, return a list of 1-pixel-sized rectangles that cover the subtile, i.e. subsubtiles of one pixel.

    Parameters:
        subtile (ee.Geometry.Rectangle): Subtile geometry in SR-ORG:6974 projection from subtiles
        scale (float): Pixel resolution in meters (e.g., in theory 250 for MODIS)

    Returns:
        ee.List of ee.Geometry.Rectangle: Each geometry is the extent of one MODIS pixel
    """
    # Get bounds of the subtile
    coords = ee.List(subtile.coordinates().get(0))

    # Extract corners - Rectangle coordinates come as a list of 5 points (5th is same as 1st to close the polygon)
    # Bottom-left and top-right corners
    x_min = ee.Number(ee.List(coords.get(0)).get(0))
    y_min = ee.Number(ee.List(coords.get(0)).get(1))
    x_max = ee.Number(ee.List(coords.get(2)).get(0))
    y_max = ee.Number(ee.List(coords.get(2)).get(1))

    # Calculate width and height
    width = x_max.subtract(x_min)
    height = y_max.subtract(y_min)

    # Calculate number of rows and cols
    # Use ceiling to ensure we cover the entire subtile, even if it means some pixels might extend slightly beyond
    n_cols = width.divide(scale).ceil().toInt()
    n_rows = height.divide(scale).ceil().toInt()

    # Loop over rows and cols to generate rectangles
    def make_row(row):
        row = ee.Number(row)
        def make_col(col):
            col = ee.Number(col)
            
            # Calculate pixel coordinates
            x0 = x_min.add(col.multiply(scale))
            x1 = x0.add(scale)
            
            # For y, we start from the top (y_max) and move down
            y1 = y_max.subtract(row.multiply(scale))
            y0 = y1.subtract(scale)
            
            # Ensure x1 and y0 don't exceed tile boundaries
            x1 = ee.Number.min(x1, x_max)
            y0 = ee.Number.max(y0, y_min)

            geom = ee.Geometry.Rectangle([x0, y0, x1, y1], 'SR-ORG:6974', geodesic=False)
            
            return geom
        return ee.List.sequence(0, n_cols.subtract(1)).map(make_col)

    pixel_geometries = ee.List.sequence(0, n_rows.subtract(1)).map(make_row).flatten()
    
    return pixel_geometries; 

def get_pixel_geoms(subtiles, scale=250, print_progress=False):
    """
    Given a list of subtile geometries, return a list of 1-pixel-sized rectangles that cover each subtile.

    Parameters:
        subtiles (list): List of subtile geometries in SR-ORG:6974 projection
        scale (int): Pixel resolution in meters (e.g., in theory 250 for MODIS)
        print_progress (bool): Whether to print progress (default is False)
    
    Returns:
        list: List of ee.Lists made of ee.Geometry.Rectangle, each geometry is one MODIS pixel (sized)
    """
    # Initialise list
    pixel_geometries = []

    # Iterate over subtiles
    for i,subtile in enumerate(subtiles):
        # Append ee.List of pixel geometries for a given subtile to a list
        pixel_geometries.append(generate_pixel_geometries(subtile, scale=scale))
        if print_progress: print(i, 'of', len(subtiles), 'subtiles processed')

    return pixel_geometries

def plot_raw_evi(pixel_geometry, modis_evi, scale, pixel_label="Pixel"):
    """
    Plots the raw EVI time series for a given pixel geometry.

    Parameters:
        pixel_geometry (ee.Geometry or dict): Pixel rectangle geometry or dictionary
                                                with geometry
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        scale (int): Scale of the dataset in meters
        pixel_label (str): Optional label for the pixel
    """
    if isinstance(pixel_geometry, dict):
        pixel_geometry = ee.Geometry(pixel_geometry)

    # Get the EVI time series
    try:
        evi_region = modis_evi.getRegion(pixel_geometry, scale=scale).getInfo()
    except Exception as e:
        print(f"Error fetching EVI data: {e}")
        return

    # Convert to DataFrame
    evi_data = []
    for row in evi_region[1:]:  # Skip header
        try:
            timestamp = pd.to_datetime(row[3], unit='ms', errors='coerce')
            evi = row[4] if isinstance(row[4], (int, float)) else np.nan
            if pd.notnull(timestamp) and pd.notnull(evi):
                evi_data.append([timestamp, evi])
        except Exception:
            continue

    if not evi_data:
        print("No valid EVI data found for this pixel.")
        return

    df = pd.DataFrame(evi_data, columns=["date", "EVI"])
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)

    # Plot
    plt.figure(figsize=(12, 3))
    plt.plot(df.index, df["EVI"], color="green", label="Raw EVI")
    plt.title(f"Raw EVI Time Series for {pixel_label}")
    plt.xlabel("Date")
    plt.ylabel("EVI")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def filter_pixels_by_roi(modis_evi, roi):
    """
    Filters pixels in sinusoidal tile to only ones that intersect the region of interest.

    Parameters:
        modis_evi (ee.ImageCollection): EVI data from MODIS as an Image Collection.
        roi (ee.Geometry or str): Region of interest as a geometry or country name (WGS84).

    Returns:
        ee.ImageCollection: The same Image collection of MODIS EVI data but without the 
        pixels that do not intersect the region of interest.
    """
    if isinstance(roi, str):
        # If roi is a string (name of country), get the geometry of the region
        roi = get_roi_geometry(roi)

    filtered_modis_evi = modis_evi.filterBounds(roi)  # Filter by the tile geometry

    return filtered_modis_evi

def clean_modis(modis_evi, pixel_geometries, threshold_fraction=0.293, listlist=False):
    """
    Filters the MODIS EVI ImageCollection by masking out pixels with less than threshold_fraction valid data.

    Parameters:
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        pixel_geometries (list or ee.List): List of pixel geometries or list of lists of pixel geometries
        threshold_fraction (float): Fraction of valid observations required (default ~29.3%)
        listlist (bool): If True, pixel_geometries is a list of lists (default False)

    Returns:
        ee.ImageCollection: Masked MODIS EVI ImageCollection
    """

    # Flatten nested lists if needed
    if listlist:
        pixel_geometries = ee.List(pixel_geometries).flatten()
    else:
        pixel_geometries = ee.List(pixel_geometries)

    total_images = modis_evi.size()

    # Create a binary mask image per image: 1 where EVI valid, 0 elsewhere
    def mask_valid(img):
        return img.select('EVI').mask().rename('valid')

    valid_mask_ic = modis_evi.map(mask_valid)

    # Sum valid masks across all images -> image where pixel value = count of valid observations
    valid_counts_img = valid_mask_ic.reduce(ee.Reducer.sum()).rename('valid_count')

    # Calculate threshold count
    threshold_count = ee.Number(total_images).multiply(threshold_fraction)

    # Create mask image: 1 where valid_count >= threshold, else 0
    valid_pixels_mask = valid_counts_img.gte(threshold_count)

    # Clip the mask to the pixels geometries area for efficiency
    pixel_fc = ee.FeatureCollection(pixel_geometries.map(lambda g: ee.Feature(ee.Geometry(g))))
    valid_pixels_mask = valid_pixels_mask.updateMask(valid_pixels_mask).clip(pixel_fc.geometry())

    # Mask each image by this valid pixels mask
    def mask_image(img):
        return img.updateMask(valid_pixels_mask)

    filtered_collection = modis_evi.map(mask_image)

    return filtered_collection

def remove_seasonality(subtile, modis_evi, scale=250):
    """
    Remove seasonality from MODIS EVI data within one or more subtiles.

    Parameters:
        subtile (ee.Geometry or list or ee.List): Geometry or list of geometries (Python or Earth Engine)
        modis_evi (ee.ImageCollection): MODIS EVI ImageCollection
        scale (int): Resolution in meters (default: 250)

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

    # Normalize 'subtile' input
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
        #if len(group) >= 24:
        group = group.sort_values('date')
        try:
            decomposition = seasonal_decompose(
                group['EVI'], model='additive', period=23, extrapolate_trend='freq'
            )
            group['deseasonalized_EVI'] = decomposition.trend + decomposition.resid
            results.append(group)
        except Exception as e:
            print(f"Decomposition failed for pixel {pixel_id}: {e}")

    if results:
        return pd.concat(results).reset_index(drop=True)
    else:
        print("No time series could be decomposed.")
        return pd.DataFrame()
    
def plot_evi_and_deseasonal(deseasonal_df, pixel_id=0, plot_evi=True, plot_seasonal=True,):
    """
    Plot the original EVI and deseasonalized EVI, and the extracted seasonal component separately.

    Parameters:
        deseasonal_df (pd.DataFrame): DataFrame with 'pixel_id', 'EVI', and 'deseasonalized_EVI'
        pixel_id (int): Pixel ID to plot (default is 0)
        plot_evi (bool): Whether to plot the original EVI and deseasonalized EVI (default is True)
        plot_seasonal (bool): Whether to plot the seasonal component (default is True)
    """
    if deseasonal_df.empty:
        print("The DataFrame is empty. Nothing to plot.")
        return

    required_columns = ['pixel_id', 'EVI', 'deseasonalized_EVI']
    for col in required_columns:
        if col not in deseasonal_df.columns:
            print(f"Missing '{col}' column in the DataFrame.")
            return

    # Select first pixel
    first_pixel_id = deseasonal_df['pixel_id'].unique()[pixel_id]
    df_pixel = deseasonal_df[deseasonal_df['pixel_id'] == first_pixel_id].copy()
    df_pixel.sort_index(inplace=True)

    # Calculate implied seasonal component
    df_pixel['seasonal_component'] = df_pixel['EVI'] - df_pixel['deseasonalized_EVI']

    # Plot
    # Plot for EVI and deseasonalized EVI
    if plot_evi:
        plt.figure(figsize=(14, 2))
        plt.plot(df_pixel.index, df_pixel['EVI'], label='Original EVI', color='orange')
        plt.plot(df_pixel.index, df_pixel['deseasonalized_EVI'], label='Deseasonalized EVI', color='blue')
        plt.legend(loc='best')
        plt.xlabel('Date')
        plt.ylabel('EVI')
        plt.title(f'EVI and Deseasonalization - Pixel ID {first_pixel_id}')
        plt.grid(True)

    # Plot for seasonal component
    if plot_seasonal:
        plt.figure(figsize=(14, 2))
        plt.plot(df_pixel.index, df_pixel['seasonal_component'], label='Seasonal Component (EVI - Deseasonalized)', color='green')
        plt.title(f'Seasonal Component - Pixel ID {first_pixel_id}')
        plt.xlabel('Date')
        plt.ylabel('Seasonal Component')
        plt.legend()
        plt.grid(True)

    # Show plots
    plt.show()
        
def interpolate_missing_evi(df, pixel_id_col='pixel_id', evi_col='deseasonalized_EVI'):
    """
    Linearly interpolates missing values in the deseasonalized_EVI column
    for each pixel_id group in the DataFrame.

    Parameters:
    - df (pd.DataFrame): DataFrame containing pixel_id and deseasonalized_EVI columns.
    - pixel_id_col (str): Name of the pixel ID column.
    - evi_col (str): Name of the deseasonalized EVI column.

    Returns:
    - pd.DataFrame: DataFrame with interpolated EVI values.
    """
    interpolated_df = df.groupby(pixel_id_col).apply(
        lambda group: group.assign(**{evi_col: group[evi_col].interpolate(method='linear')})).reset_index(drop=True)
    return interpolated_df

def whittaker_smooth(x, lmbd):
    """
    Whittaker smoother using penalized least squares.
    
    Parameters:
    - x (np.ndarray): 1D array with NaNs for missing values.
    - lmbd (float): Smoothing parameter.
    
    Returns:
    - np.ndarray: Smoothed values.
    """
    
    x = np.asarray(x)
    n = len(x)
    
    # Indices where data is valid
    #valid = ~np.isnan(x)
    y = np.nan_to_num(x)  # Replace NaNs with zeros
    
    # Weight matrix: 1 where data is valid, 0 where NaN
    W = diags(x.astype(float), 0)
    
    # 2nd-order difference matrix
    E = eye(n, format='csc')
    D = E[2:] - 2 * E[1:-1] + E[:-2]
    
    A = W + lmbd * D.T @ D
    b = W @ y
    
    z = spsolve(A, b)
    return z


def smooth_evi_whittaker(treated_df, pixel_id_col='pixel_id', evi_col='deseasonalized_EVI', lmbd=10):
    """
    Applies Whittaker smoothing to each pixel's deseasonalized_EVI time series.

    Parameters:
    - treated_df (pd.DataFrame): DataFrame with pixel_id and deseasonalized_EVI columns.
    - pixel_id_col (str): Column with pixel IDs.
    - evi_col (str): Column with EVI values (may contain NaNs).
    - lmbd (float): Smoothing parameter; higher = smoother.

    Returns:
    - pd.DataFrame: DataFrame with an additional column: 'smoothed_EVI'.
    """
    def smooth_group(group):
        y = group[evi_col].values
        smoothed = whittaker_smooth(y, lmbd)
        group['whittaker_EVI'] = smoothed
        return group

    return treated_df.groupby(pixel_id_col, group_keys=False).apply(smooth_group)


def get_maximum_clean_smooth(treated_df):
    """
    Save the maximum value of between the smoothed EVI and the clean EVI.
    Parameters:
        treated_df (pd.DataFrame): DataFrame with 'deseasonalized_EVI' and 'whittaker_EVI' columns.
    
    Returns:
        pd.DataFrame: DataFrame with an additional column 'max_clean_smooth' containing the maximum values.
    """
    if treated_df.empty:
        print("The DataFrame is empty. Nothing to plot.")
        return

    # Compare the two columns and get the maximum
    treated_df['max_clean_smooth'] = treated_df[['deseasonalized_EVI', 'whittaker_EVI']].max(axis=1)
    return treated_df

def difference_between_clean_smooth(treated_df):
    """
    Save the difference between the smoothed EVI and the clean EVI.
    Parameters:
        treated_df (pd.DataFrame): DataFrame with 'deseasonalized_EVI' and 'whittaker_EVI' columns.
    
    Returns:
        pd.DataFrame: DataFrame with an additional column 'difference_clean_smooth' containing the absolute differences.
    """
    if treated_df.empty:
        print("The DataFrame is empty. Nothing to plot.")
        return

    # Compare the two columns and get the difference
    treated_df['difference_clean_smooth'] = abs(treated_df['whittaker_EVI'] - treated_df['deseasonalized_EVI'])
    return treated_df

def calc_weights(treated_df, d_max):
    """
    Calculate weights based on the difference between clean and smoothed EVI.
    Parameters:
        treated_df (pd.DataFrame): DataFrame with 'whittaker_EVI', 'deseasonalized_EVI', and 'difference_clean_smooth' columns.
        d_max (float): Maximum value for normalization.
    Returns:
        pd.DataFrame: DataFrame with an additional column 'weights' containing the calculated weights.
    """
    if treated_df.empty:
        print("The DataFrame is empty. Nothing to plot.")
        return

    # Calculate weights
    treated_df['weights'] = np.where(treated_df['whittaker_EVI'] > treated_df['deseasonalized_EVI'], 1,(d_max - treated_df['difference_clean_smooth']) / d_max)
    return treated_df

def custom_savitzky_golay(y, window_length, polyorder):
    """
    Applies a Savitzky-Golay filter to a 1D numpy array y.
    
    Parameters:
      y : 1D numpy array of numeric data (without NaNs)
      window_length : odd integer specifying the length of the smoothing window.
      polyorder : integer specifying the polynomial order for the fit.
      
    Returns:
      y_smoothed : 1D numpy array containing the smoothed values (same length as y).
    """
    # Ensure that window_length is odd and at least polyorder+2
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd")
    if window_length < polyorder + 2:
        raise ValueError("window_length is too short for the polynomial order")
    
    half_window = window_length // 2

    # Create an array for positions relative to the center of the window.
    # For a window_length=7, this will be: [-3, -2, -1, 0, 1, 2, 3]
    x = np.arange(-half_window, half_window + 1, dtype=float)

    # Build the Vandermonde matrix with increasing powers.
    # Each row corresponds to a position in the window.
    A = np.vander(x, N=polyorder + 1, increasing=True)

    # Compute the matrix pseudoinverse and take the first row.
    # This row gives the filter coefficients for the zeroth derivative (i.e. for smoothing).
    coeffs = np.linalg.pinv(A)[0]

    # To handle boundaries, pad the data array using reflection.
    # Padding size is half_window on both sides.
    y_padded = np.concatenate((
        y[1:half_window+1][::-1],  # Reflect the left border
        y,
        y[-half_window-1:-1][::-1]  # Reflect the right border
    ))
    
    # Convolve the padded signal with the filter kernel.
    # Note: np.convolve uses the reversed kernel to mimic a moving dot product.
    y_smoothed = np.convolve(y_padded, coeffs[::-1], mode='valid')
    return y_smoothed

def savitzky_golay_smooth_no_package(df, pixel_id_col='pixel_id', evi_col='deseasonalized_EVI',
                                    output_col='savitzky_golay_EVI', window_length=7, polyorder=2):
    """
    Applies a custom-built Savitzky-Golay smoothing filter to each pixel's time series.
    
    It first converts the specified EVI column to numeric, then interpolates missing values
    (to prevent propagation of NaNs), and finally applies the custom filter.
    
    Parameters:
      df : pd.DataFrame
          DataFrame containing at least the columns for pixel_id and EVI.
      pixel_id_col : str
          Column name for grouping (e.g., pixel identifier).
      evi_col : str
          Column name that holds the EVI values (or any variable to be smoothed).
      output_col : str
          Name for the output smoothed column.
      window_length : int
          Odd integer representing the number of data points in each local fitting window.
      polyorder : int
          Order of the polynomial used in local fitting.
    
    Returns:
      pd.DataFrame :
          DataFrame with an additional column named output_col containing the smoothed series.
    """
    
    def smooth_group(group):
        # Convert the column to numeric, coercing errors to NaN.
        group[evi_col] = pd.to_numeric(group[evi_col], errors='coerce')
        # Interpolate missing values (if any) using linear interpolation.
        y_interp = group[evi_col].interpolate(limit_direction='both').values
        
        # If the series is too short, leave it unsmoothed.
        if len(y_interp) < window_length:
            group[output_col] = y_interp
        else:
            smoothed = custom_savitzky_golay(y_interp, window_length, polyorder)
            group[output_col] = smoothed
        return group

    return df.groupby(pixel_id_col, group_keys=False).apply(smooth_group).reset_index(drop=True)

def plot_series(treated_df, pixel_id=0, cols_to_plot=None, title=None):
    """
    Plot the original EVI, deseasonalized EVI, and the seasonal component
    (as the difference between the two) for the first pixel.

    Parameters:
        treated_df (pd.DataFrame): DataFrame with 'pixel_id' and given column names to plot
        pixel_id (int): Pixel ID to plot (default is 0)
        cols_to_plot (list of strs): List of column names to plot (default is None, which raises error)
        title (str): Title for the plot (default is None, which uses a default title)
    """
    if treated_df.empty:
        print("The DataFrame is empty. Nothing to plot.")
        return
    if cols_to_plot is None:
        raise ValueError("No columns specified to plot. Please provide a list of column names.")

    required_columns = ['pixel_id'].append(cols_to_plot) if cols_to_plot else ['pixel_id']
    for col in required_columns:
        if col not in treated_df.columns:
            print(f"Missing '{col}' column in the DataFrame.")
            return

    # Select first pixel
    first_pixel_id = treated_df['pixel_id'].unique()[pixel_id]
    df_pixel = treated_df[treated_df['pixel_id'] == first_pixel_id].copy()
    df_pixel.sort_index(inplace=True)

    # Plot
    # Plot for EVI and deseasonalized EVI
    plt.figure(figsize=(14, 2))
    for col in cols_to_plot:
        if col in df_pixel.columns:
            plt.plot(df_pixel['date'], df_pixel[col], label=col)
    plt.legend(loc='best')
    plt.xlabel('Date')
    plt.ylabel('EVI')
    if title is None:
        plt.title(f'Treated Time Series - Pixel ID {first_pixel_id}')
    else:
        plt.title(title, ' - Pixel ID', pixel_id)
    plt.grid(True)

    # Show plots
    plt.show()

def custom_savitzky_golay(y, window_length, polyorder):
    """
    Custom Savitzky-Golay smoother using least squares fit.
    Parameters:
        y : 1D numpy array of numeric data (without NaNs)
        window_length : odd integer specifying the length of the smoothing window.
        polyorder : integer specifying the polynomial order for the fit.
    Returns:
        y_smoothed : 1D numpy array containing the smoothed values (same length as y).
    """
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd")
    if window_length < polyorder + 2:
        raise ValueError("window_length too small for polyorder")
    
    half_window = window_length // 2
    x = np.arange(-half_window, half_window + 1)
    A = np.vander(x, polyorder + 1, increasing=True)
    coeffs = np.linalg.pinv(A)[0]  # smoothing kernel (for center point)

    y_padded = np.concatenate((
        y[1:half_window+1][::-1],
        y,
        y[-half_window-1:-1][::-1]
    ))
    
    return np.convolve(y_padded, coeffs[::-1], mode='valid')


def upper_envelope_savgol(N0, window_length=7, polyorder=2, max_iter=10):
    """
    Applies iterative upper-envelope Savitzky-Golay smoothing to a 1D time series.
    Removes downward spikes from clouds.
    
    Parameters:
    - N0: 1D numpy array (EVI time series)
    - window_length, polyorder: for Savitzky-Golay filter
    - max_iter: maximum number of iterations to avoid infinite loops
    
    Returns:
    - final_smoothed: best-fit Nk
    - fit_index_list: list of Fk values from each iteration
    """
    N0 = np.asarray(N0, dtype=float)
    if np.any(np.isnan(N0)):
        raise ValueError("Time series contains NaNs. Please interpolate first.")
    
    # First smoothed curve
    Ntr = custom_savitzky_golay(N0, window_length, polyorder)
    
    # Step 1: remove downward spikes
    N1 = np.maximum(N0, Ntr)
    
    # Step 2: compute weights
    di = np.abs(N0 - Ntr)
    dmax = np.max(di) if np.max(di) != 0 else 1  # avoid divide by zero
    Wi = np.where(N0 >= Ntr, 1, 1 - di / dmax)
    
    Nk = N1.copy()
    Fk_list = []
    
    for _ in range(max_iter):
        Nfit = custom_savitzky_golay(Nk, window_length, polyorder)
        Nk_new = np.maximum(N0, Nfit)
        Fk = np.sum(np.abs(Nk_new - N0) * Wi)
        Fk_list.append(Fk)
        
        if len(Fk_list) >= 3:
            if Fk_list[-2] <= Fk_list[-1] and Fk_list[-2] <= Fk_list[-3]:
                # Minimum Fk found at previous iteration
                best_idx = np.argmin(Fk_list)
                return all_Nk[best_idx], Fk_list
        
        # Save Nk for later
        if 'all_Nk' not in locals():
            all_Nk = [Nk_new.copy()]
        else:
            all_Nk.append(Nk_new.copy())
        
        Nk = Nk_new
    
    # If loop completes without early exit
    best_idx = np.argmin(Fk_list)
    return all_Nk[best_idx], Fk_list

def apply_envelope_smoothing(df, pixel_id_col='pixel_id', evi_col='deseasonalized_EVI',
                             output_col='envelope_EVI', window_length=7, polyorder=2):
    def smooth_group(group):
        group[evi_col] = pd.to_numeric(group[evi_col], errors='coerce')
        y = group[evi_col].interpolate(limit_direction='both').values
        smoothed, _ = upper_envelope_savgol(y, window_length, polyorder)
        group[output_col] = smoothed
        return group
    
    return df.groupby(pixel_id_col, group_keys=False).apply(smooth_group).reset_index(drop=True)

def theil_sen_slope_intercept(x, y):
    """Compute Theil-Sen slope and intercept for a time series (x, y)."""
    n = len(x)
    slopes = [(y[j] - y[i]) / (x[j] - x[i])
              for i in range(n) for j in range(i + 1, n) if x[j] != x[i]]
    
    if len(slopes) == 0:
        slope = 0
    else:
        slope = np.median(slopes)
        
    intercepts = y - slope * x
    intercept = np.median(intercepts)
    
    return slope, intercept

def pixel_trend_analysis(df, pixel_id_col='pixel_id', time_col='time', value_col='whittaker_evi',
                         tau_thresh=0.2, p_thresh=0.05):
    """
    Perform Mann-Kendall and Theil-Sen trend analysis per pixel.
    
    Parameters:
        df : pd.DataFrame
            Must contain pixel_id, time, and EVI values.
        pixel_id_col : str
        time_col : str
        value_col : str
        tau_thresh : float
        p_thresh : float
        
    Returns:
        pd.DataFrame with pixel_id, tau, p, slope, intercept, keep_flag (True/False).
    """
    
    results = []
    
    for pixel_id, group in df.groupby(pixel_id_col):
        x = pd.to_numeric(group[time_col], errors='coerce').values
        y = pd.to_numeric(group[value_col], errors='coerce').values
        
        # Remove NaNs
        valid = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[valid], y[valid]
        
        if len(x) < 3:
            # Not enough data to analyze
            results.append({
                'pixel_id': pixel_id,
                'tau': np.nan,
                'p': np.nan,
                'slope': np.nan,
                'intercept': np.nan,
                'keep': False
            })
            continue
        
        # Mann-Kendall test
        tau, p = kendalltau(x, y)
        
        # Theil-Sen slope + intercept
        slope, intercept = theil_sen_slope_intercept(x, y)
        
        # Filter condition
        keep = not (-tau_thresh < tau < tau_thresh and p > p_thresh)
        
        results.append({
            'pixel_id': pixel_id,
            'tau': tau,
            'p': p,
            'slope': slope,
            'intercept': intercept,
            'keep': keep
        })
    
    return pd.DataFrame(results)

def calculate_percent_change(
    df,
    pixel_id_col='pixel_id',
    lat_col='latitude',
    lon_col='longitude',
    time_col='date',
    value_col='whittaker_evi',
    include_dates=False
):
    """
    Calculates % EVI change per pixel over time, preserving pixel ID, lat/lon, and optional dates.

    Parameters:
        df (pd.DataFrame): Input DataFrame with pixel_id, lat/lon, date, and EVI columns.
        pixel_id_col (str): Column name for pixel ID.
        lat_col (str): Column for latitude.
        lon_col (str): Column for longitude.
        time_col (str): Column for datetime.
        value_col (str): Column for EVI values.
        include_dates (bool): If True, also include start and end date.

    Returns:
        pd.DataFrame: One row per pixel with ID, location, EVI start/end, % change, and optionally dates.
    """
    result = []

    for pixel_id, group in df.groupby(pixel_id_col):
        group_sorted = group.sort_values(time_col)
        series = group_sorted[[time_col, value_col, lat_col, lon_col]].dropna(subset=[value_col])

        if len(series) < 2:
            continue  # not enough valid data

        start_val = series[value_col].iloc[0]
        end_val = series[value_col].iloc[-1]
        start_date = series[time_col].iloc[0]
        end_date = series[time_col].iloc[-1]

        lat = series[lat_col].iloc[0]
        lon = series[lon_col].iloc[0]

        if start_val == 0 or np.isnan(start_val) or np.isnan(end_val):
            percent_change = np.nan
        else:
            percent_change = 100 * (end_val - start_val) / abs(start_val)

        row = {
            'pixel_id': pixel_id,
            'latitude': lat,
            'longitude': lon,
            'evi_start': start_val,
            'evi_end': end_val,
            'percent_change': percent_change
        }

        if include_dates:
            row['start_date'] = start_date
            row['end_date'] = end_date

        result.append(row)

    return pd.DataFrame(result)

def map_evi_change_by_pixel(df, scale=250, lat_col='latitude', lon_col='longitude',
                             start_evi_col='start_EVI', end_evi_col='end_EVI',
                             change_col='percent_change'):
    """
    Maps EVI percent change for each pixel as colored squares on a folium interactive map.

    Args:
        df (pd.DataFrame): Must contain latitude, longitude, and either:
                           - start_EVI and end_EVI columns, or
                           - a precomputed percent_change column.
        scale (float): Pixel size in meters (default 250).
        lat_col, lon_col: Column names for latitude and longitude.
        start_evi_col, end_evi_col: Used if percent_change isn't given.
        change_col: Column name for percent change (if precomputed).

    Returns:
        folium.Map: Interactive map with colored pixel squares.
    """
    # Calculate percent change if not already present
    if change_col not in df.columns:
        if start_evi_col in df.columns and end_evi_col in df.columns:
            df[change_col] = 100 * (df[end_evi_col] - df[start_evi_col]) / df[start_evi_col]
        else:
            raise ValueError("You must provide either a percent_change column or both start and end EVI columns.")

    # Clip extreme values for colormap stability
    vmin, vmax = -100, 100
    df[change_col] = df[change_col].clip(vmin, vmax)

    # Set up colormap
    colormap = cm.LinearColormap(colors=['red', 'white', 'green'], vmin=vmin, vmax=vmax)
    colormap.caption = '% EVI Change'

    # Approximate meter to degree conversion (rough, near equator)
    meters_per_degree = 111320
    pixel_half_deg = scale / (2 * meters_per_degree)

    # Create pixel boxes as GeoJSON features
    features = []
    for _, row in df.iterrows():
        lat, lon = row[lat_col], row[lon_col]
        change = row[change_col]

        pixel = box(lon - pixel_half_deg, lat - pixel_half_deg,
                    lon + pixel_half_deg, lat + pixel_half_deg)

        feature = {
            "type": "Feature",
            "geometry": mapping(pixel),
            "properties": {
                "percent_change": round(change, 2),
                "style": {
                    "fillColor": colormap(change),
                    "color": "black",
                    "weight": 0.5,
                    "fillOpacity": 0.7
                }
            }
        }
        features.append(feature)

    # Build folium map
    center = [df[lat_col].mean(), df[lon_col].mean()]
    fmap = folium.Map(location=center, zoom_start=8, control_scale=True)

    GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda feature: feature["properties"]["style"],
        tooltip=folium.GeoJsonTooltip(fields=["percent_change"], aliases=["% Change"])
    ).add_to(fmap)

    colormap.add_to(fmap)
    return fmap

import ee
import geemap
import pandas as pd
from shapely.geometry import box
from shapely.ops import transform
import pyproj

def display_sinusoidal_pixels_on_gee(df, scale=250,
                                      lat_col='latitude', lon_col='longitude',
                                      start_evi_col='start_EVI', end_evi_col='end_EVI',
                                      change_col='percent_change',
                                      vmin=-100, vmax=100):
    """
    Display EVI % change pixels in sinusoidal projection on a GEE map using geemap.

    Args:
        df (pd.DataFrame): Must contain latitude, longitude in WGS84,
                           and either percent_change or start/end EVI columns.
        scale (int): Pixel size in meters (default 250).
    """
    # Calculate percent change if not provided
    if change_col not in df.columns:
        if start_evi_col in df.columns and end_evi_col in df.columns:
            df[change_col] = 100 * (df[end_evi_col] - df[start_evi_col]) / df[start_evi_col]
        else:
            raise ValueError("Provide either 'percent_change' or both 'start_EVI' and 'end_EVI' columns.")

    # Clip change values for display stability
    df[change_col] = df[change_col].clip(vmin, vmax)

    # Set up projection: MODIS Sinusoidal (SR-ORG:6974)
    sinusoidal_proj = ee.Projection('SR-ORG:6974')

    # Transformer from WGS84 to Sinusoidal
    wgs84 = pyproj.CRS('EPSG:4326')
    sinu = pyproj.CRS.from_proj4('+proj=sinu +R=6371007.181 +nadgrids=@null +wktext')
    to_sinu = pyproj.Transformer.from_crs(wgs84, sinu, always_xy=True).transform

    features = []
    half = scale / 2

    for _, row in df.iterrows():
        lon, lat = row[lon_col], row[lat_col]
        change = row[change_col]

        # Project point to sinusoidal space
        x, y = to_sinu(lon, lat)

        # Create square pixel
        geom = ee.Geometry.Rectangle([x - half, y - half, x + half, y + half], proj=sinusoidal_proj)

        # Create EE Feature with style info (no border)
        feat = ee.Feature(geom, {
            'percent_change': change,
            'style': {
                'color': '00000000',  # Transparent border
                'fillColor': change,
                'width': 0
            }
        })
        features.append(feat)

    fc = ee.FeatureCollection(features)

    # Create visualization parameters
    vis_params = {
        'min': vmin,
        'max': vmax,
        'palette': ['red', 'white', 'green'],
        'opacity': 0.8
    }

    # Create map, center on average point
    center = [df[lat_col].mean(), df[lon_col].mean()]
    Map = geemap.Map(center=center, zoom=5)
    Map.addLayer(fc.style(**vis_params), {}, "EVI % Change (Sinusoidal)")
    Map.add_colorbar(vis_params, label='% EVI Change')
    return Map


##########--------------------------- Server-Side ---------------------------##########

def filter_pixels_by_roi_server(pixel_geometries, roi):
    """
    Filters a list of ee.Lists of ee.Geometry (Sinusoidal) based on intersection with a region of interest (ROI),
    staying entirely in the Sinusoidal projection and fully server-side.

    Parameters:
        pixel_geometries (list): List of ee.Lists containing ee.Geometry (Sinusoidal).
        roi (ee.Geometry or str): ROI to intersect with. Can be an ee.Geometry or a country name (string).

    Returns:
        ee.List: A flattened ee.List of geometries intersecting the ROI.
    """
    # Convert country name to ee.Geometry if needed
    if isinstance(roi, str):
        roi = get_roi_geometry(roi)

    def filter_single_list(geom_list):
        # Convert ee.List of ee.Geometry to ee.FeatureCollection
        fc = ee.FeatureCollection(geom_list.map(lambda g: ee.Feature(g)))
        # Filter by intersection with ROI
        fc_filtered = fc.filterBounds(roi)
        # Return back as ee.List of geometries
        return fc_filtered.aggregate_array('geometry')

    # Map over the outer list of ee.Lists and flatten
    filtered_lists = [filter_single_list(geom_list) for geom_list in pixel_geometries]
    return ee.List(filtered_lists).flatten()


