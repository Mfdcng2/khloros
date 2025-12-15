import ee
import math
import geemap
import zipfile
import geopandas as gpd
from matplotlib import colors
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd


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

def get_roi_from_kmz(kmz_path: str):
    """ 
    Extracts a region of interest (ROI) from a KMZ file and converts it to an Earth Engine Polygon.
    
    Parameters:
    - kmz_path (str): path to the KMZ file containing the KML data.

    Returns:
    - ee.Geometry.Polygon: An Earth Engine Polygon representing the ROI.
    """
    if not kmz_path.endswith('.kmz'):
        raise ValueError("The provided path must be a KMZ file.")

    # extract name from kmz file
    name = kmz_path.split('/')[-1].split('.')[0]

    # Unzip KMZ
    with zipfile.ZipFile(kmz_path, 'r') as kmz:
        kmz.extractall('temp_folder/' + name + '/')

    for f in os.listdir('temp_folder/' + name + '/'):
        if f.endswith('.kml'):
            kml_file = os.path.join('temp_folder/'+ name + '/', f)
            break

    if kml_file is None:
        raise ValueError("No KML file found inside the KMZ.")

    # Read the KML
    gdf = gpd.read_file(kml_file)
    
    if gdf.empty:
        raise ValueError("No geometries found in the KMZ/KML file.")

    # Collect all polygons
    polys = []
    for geom in gdf.geometry:
        if geom.is_empty:
            continue
        # Convert Polygon or MultiPolygon
        if geom.geom_type == "Polygon":
            coords = list(geom.exterior.coords)
            coords2d = [[x, y] for x, y, *_ in coords]
            polys.append(coords2d)
        elif geom.geom_type == "MultiPolygon":
            for poly in geom.geoms:
                coords = list(poly.exterior.coords)
                coords2d = [[x, y] for x, y, *_ in coords]
                polys.append(coords2d)
        else:
            raise ValueError(f"Unsupported geometry type: {geom.geom_type}")

    if not polys:
        raise ValueError("No valid polygons found in the KMZ.")

    # Return ee.Geometry
    if len(polys) == 1:
        return ee.Geometry.Polygon(polys[0])
    else:
        return ee.Geometry.MultiPolygon(polys)


def get_collection(collection_name: str, roi: ee.Geometry, start_date: str, end_date: str, band: str ='EVI', transform: bool = True):
    """
    Load data from a given Earth Engine product for a specific region of interest (roi), time period and band.
    
    Parameters:
    - collection_name (str): The Earth Engine collection ID (e.g., "MODIS/061/MOD13Q1").
    - roi (ee.Geometry): The region of interest as an Earth Engine Geometry.
    - start_date (str): Start date in 'YYYY-MM-DD' format.
    - end_date (str): End date in 'YYYY-MM-DD' format.
    - band (str): The band to select from the collection (default is 'EVI').

    Returns:
    - ee.ImageCollection: An Earth Engine ImageCollection containing the specified data.
    - scale (float): The scale of the images in the collection.
    """
    # Define projection
    projection = ee.ImageCollection(collection_name).first().select(0).projection()

    if roi is not None and transform:
        # Ensure the roi geometry is in the same projection as the collection
        roi = roi.transform(projection, maxError=1)

    if band is None:
        if roi is None:
            collection = ee.ImageCollection(collection_name) \
                .filterDate(start_date, end_date)
        else:
            collection = ee.ImageCollection(collection_name) \
                .filterDate(start_date, end_date) \
                .filterBounds(roi)
    else:
        if roi is None:
            collection = ee.ImageCollection(collection_name) \
                .filterDate(start_date, end_date) \
                .select(band)
        else:
            collection = ee.ImageCollection(collection_name) \
                .filterDate(start_date, end_date) \
                .filterBounds(roi) \
                .select(band)

    return collection


def cleaning_collection(collection: ee.ImageCollection, threshold=0.293):
    """
    Masks out pixels with fewer 29.3% valid points in time series (threshold for Theil-Sen estimation).
    Returns both the cleaned collection and the mask for downstream use.

    Parameters:
    - collection (ee.ImageCollection): the collection to clean.
    - threshold (float): the fraction of valid observations required (default is 0.293).

    Returns:
    - ee.ImageCollection: The cleaned collection with invalid pixels masked out.
    - ee.Image: A mask image indicating valid pixels.
    """
    # Count total number of images
    n_images = collection.size()

    # Count valid observations per pixel
    valid_counts = collection.map(lambda img: img.mask()).sum()

    # Compute threshold (29.3%)
    threshold_count = ee.Number(n_images).multiply(threshold)

    # Create a valid-data mask
    valid_mask = valid_counts.gte(threshold_count)

    # Function to apply valid_mask to each image in collection
    def apply_mask(image):
        return image.updateMask(valid_mask)
    
    # Apply the mask to the collection
    clean_collection = collection.map(apply_mask)

    return clean_collection, valid_mask


def interpolate_missing_points(collection: ee.ImageCollection, band_name: str ='EVI', valid_mask=None):
    """
    Linearly interpolates missing points temporally by walking
    through each image and filling gaps as:
        value = prev_value + (next_value - prev_value) * time_ratio

    Parameters:
    - collection (ee.ImageCollection): single-band images with a 'system:time_start' property.
    - band_name (str): name of the band to interpolate (default 'EVI').
    - valid_mask (ee.Image): optional mask to apply to all outputs.

    Returns:
    - ee.ImageCollection: An Image collection with the same length as the input, 
                            where masked pixels in each image band have been temporally 
                            interpolated points.
    """
    # Ensure the collection has same size as input collection
    collection_size = collection.size()

    # Get projection and scale
    projection = collection.first().projection()
    scale = projection.nominalScale()
    # print("Projection for interpolation (before):", projection.getInfo())

    def do_interpolation(size):
        # Sort images by time
        collection_sorted = collection.sort('system:time_start')
        # Convert to a ee.List so we can index into “previous” and “next”
        collection_list = collection_sorted.toList(size)

        # Build shifted lists for prev/next:
        # previous_list[i] = image at index max(i-1,0)
        # next_list[i]     = image at index min(i+1,n-1)
        first_image = ee.List([collection_list.get(0)])
        previous_list = first_image.cat(collection_list.slice(0, size.subtract(1)))
        last_image = ee.List([collection_list.get(size.subtract(1))])
        next_list = collection_list.slice(1).cat(last_image)

        # Zip them so each element is [[current, prev], next]
        zipped = collection_list.zip(previous_list).zip(next_list)

        def interpolate_image(element):
            # For one tuple [[curr, prev], next] (list element):
            # compute_time_ratio = (t_curr - t_prev)/(t_next - t_prev)
            # interpolated = prev + (next - prev) * time_ratio
            # fill masked points in curr with interpolated
            element_list = ee.List(element)
            next_img = ee.Image(element_list.get(1))
            pair = ee.List(element_list.get(0))
            current_img = ee.Image(pair.get(0))
            prev_img = ee.Image(pair.get(1))

            # original band and masks
            original_band = current_img.select(band_name)

            # compute time fractions
            t_curr = ee.Number(current_img.get('system:time_start'))
            t_prev = ee.Number(prev_img.get('system:time_start'))
            t_next = ee.Number(next_img.get('system:time_start'))

            time_ratio = ee.Image.constant(
                t_curr.subtract(t_prev).divide(t_next.subtract(t_prev)))

            # linear interpolation in time
            interpolated = prev_img.select(band_name).add(
                next_img.select(band_name)
                .subtract(prev_img.select(band_name))
                .multiply(time_ratio))
                #.reproject(crs=projection, scale=scale))

            # only fill where the original band was masked
            final_band = original_band.where(original_band.mask().Not(), interpolated) \
                .cast({band_name: original_band.bandTypes().get(band_name)})

            # re‐assemble: overwrite the old band with the filled one
            return current_img.addBands(final_band, overwrite=True) \
                .copyProperties(current_img, current_img.propertyNames()) #.reproject(crs=projection, scale=scale)

        # Map over every triple and turn back into an ImageCollection
        interpolated_list = zipped.map(interpolate_image)
        return ee.ImageCollection.fromImages(interpolated_list)

    # If the collection is empty, just return an empty collection.
    interpolated_collection = ee.ImageCollection(ee.Algorithms.If(
        collection_size.gt(0),
        do_interpolation(collection_size),
        ee.List([])
    ))

    # Apply a valid_mask if provided
    if valid_mask is not None:
        return interpolated_collection.map(lambda image: image.updateMask(valid_mask))
    
    return interpolated_collection


def remove_seasonal_component(collection: ee.ImageCollection, period: int =23, valid_mask=None):
    """
    Decomposes a time series into trend + seasonal components and reconstructs a deseasonalised series.
    Uses a moving-window convolution for trend and grouping by season index for seasonal means
    inspired by statsmodel's seasonal_decompose.

    Parameters:
    - collection (ee.ImageCollection): An image collection of single-band images with 'system:time_start'.
    - period (int): number of time steps in the seasonal cycle (default is 23 (16-day data points for a year on average)).
    - valid_mask (ee.Image): optional ee.Image mask to apply to output images.

    Returns:
    - ee.ImageCollection of deseasonalised images with original properties and masks.
    """
    # Get the number of images in the collection
    collection_size = collection.size()

    # Get projection and scale from the first image in the collection
    projection = collection.first().projection()
    scale = projection.nominalScale()

    # print("Projection for removing seasonality (before):", projection.getInfo())

    def do_decomposition(size):
        # Determine the band name of the first image (assumes all have same band name)
        band_name = ee.String(collection.first().bandNames().get(0))
        # Stack the time series into a single multi-band image for convolution
        time_series_image = collection.toBands()

        # Create a 1D rectangular kernel of width = period, normalized for averaging
        trend_kernel = ee.Kernel.rectangle(
            xRadius=period // 2, yRadius=0, units='pixels', normalize=True)
        # Convolve the stacked image to compute the moving-window mean (trend)
        trend_image = time_series_image.convolve(trend_kernel) #.reproject(crs=projection.crs(), scale=scale)

        # Extract the original timestamps into a list
        original_times = ee.List(collection.aggregate_array('system:time_start'))
        # Get the band names of the convolved (trend) image
        trend_band_names = trend_image.bandNames()

        # Reconstruct a collection of trend images with correct band names and timestamps
        def reconstruct_from_bands(band):
            # Find index of this band in the trend image
            index = trend_band_names.indexOf(band)
            # Get its corresponding original timestamp
            time = original_times.get(index)
            # Select and rename the band, set the timestamp
            return trend_image.select([band]) \
                    .rename(band_name) \
                    .set('system:time_start', time)
                    #.reproject(crs=projection.crs(), scale=scale) \                    

        trend_collection = ee.ImageCollection.fromImages(
            trend_band_names.map(reconstruct_from_bands))

        # Seasonal component
        # Assign each image to a season index based on its day-of-year
        def add_season_index(img):
            # day-of-year relative to the start of the year
            doy = img.date().getRelative('day', 'year')
            # Map days into bins of length (365/period), floor to integer, wrap by period
            aggregate_frequency = ee.Number(365).divide(period)
            season_idx = doy.divide(aggregate_frequency).floor().mod(period).int()
            return img.set('seasonIndex', season_idx)

        collection_with_season = collection.map(add_season_index)

        # Compute the mean image for each season index (0 to period-1)
        seasonal_means = ee.ImageCollection.fromImages(
            ee.List.sequence(0, period - 1).map(
            lambda i: collection_with_season.filter(ee.Filter.eq(
            'seasonIndex', i)).mean().reproject(crs=projection.crs(), scale=scale).set('seasonIndex', i)))

        # Join each original image to its seasonal mean (matching on seasonIndex)
        join_filter = ee.Filter.equals(
            leftField='seasonIndex', rightField='seasonIndex')
        save_best_join = ee.Join.saveFirst(matchKey='seasonal_mean')
        seasonal_joined = save_best_join.apply(collection_with_season, seasonal_means, join_filter)
        
        # Extract the saved seasonal mean image and set correct timestamp
        def extract_seasonal(img):
            return ee.Image(img.get('seasonal_mean')).set(
                'system:time_start', img.get('system:time_start'))
        
        seasonal_collection = ee.ImageCollection(seasonal_joined.map(extract_seasonal))

        # Recombine components
        # Zip original, trend, and seasonal collections into triplets
        zipped_lists = collection.toList(size) \
                          .zip(trend_collection.toList(size)) \
                          .zip(seasonal_collection.toList(size))

        def compute_components(zipped_element):
            # Unpack lists: [[orig, trend], seasonal]
            list_element = ee.List(zipped_element)
            seasonal_img = ee.Image(list_element.get(1))
            pair = ee.List(list_element.get(0))
            original_img = ee.Image(pair.get(0))
            trend_img = ee.Image(pair.get(1))

            # Deseasonalize = original - seasonal + trend
            deseasonalized = original_img.subtract(seasonal_img).add(trend_img)

            # Preserve original properties (including time)
            return deseasonalized.reproject(crs=projection,scale=scale).copyProperties(original_img, original_img.propertyNames())

        # Build the final deseasonalized collection
        all_components_list = zipped_lists.map(compute_components)

        return ee.ImageCollection.fromImages(all_components_list) \
                .map(lambda img: img.rename(band_name))

    # If empty collection, return empty; else perform decomposition
    deseasonalized_collection = ee.ImageCollection(ee.Algorithms.If(
        collection_size.gt(0),
        do_decomposition(collection_size),
        ee.List([])
    ))

    #print('Projection after deseasonalising: ', projection.getInfo())

    # Apply a valid_mask if provided
    if valid_mask is not None:
        return deseasonalized_collection.map(lambda image: image.updateMask(valid_mask))
    
    return deseasonalized_collection


def whittaker_smoothing(collection: ee.ImageCollection, lambda_param: int =10, max_iterations: int =5, valid_mask=None):
    """
    Am iterative Whittaker smoothing algorithm to smooth a time series of images.

    Parameters:
    - collection (ee.ImageCollection): the collection of images to smooth.
    - lambda_param (float): the smoothing parameter (default is 10).
    - max_iterations (int): maximum number of iterations to run (default is 5).
    - valid_mask (ee.Image): optional mask to apply to all outputs.

    Returns:
    - ee.ImageCollection: The smoothed collection of images.
    """

    # Compute the number of images in the collection
    collection_size = collection.size()

    # Get projection and scale from given image collection
    projection = collection.first().projection()
    scale = projection.nominalScale()

    #print('Projection whittaker (before): ',projection.getInfo())

    def do_smoothing(size):
        # Single smoothing iteration function for use with iterate()
        def smooth_iteration(_, previous_result):
            # Convert the accumulated result into an ImageCollection
            current_collection = ee.ImageCollection(previous_result)
            # Convert to a list for indexing neighbors
            current_list = current_collection.toList(size)
            # Prepare "previous" and "next" lists with edge padding
            first_image = ee.List([current_list.get(0)])
            previous_list = first_image.cat(current_list.slice(0, size.subtract(1)))
            last_image = ee.List([current_list.get(size.subtract(1))])
            next_list = current_list.slice(1).cat(last_image)
            # Zip neighbors: each element contains [prev, current, next]
            zipped = previous_list.zip(current_list).zip(next_list)

            def smooth_images(element):
                # Unpack the triple
                element_list = ee.List(element)
                next_img = ee.Image(element_list.get(1))
                pair = ee.List(element_list.get(0))
                prev_img = ee.Image(pair.get(0))
                current_img = ee.Image(pair.get(1))

                # Compute second difference (penalty) = prev - 2*curr + next
                penalty = prev_img.subtract(current_img.multiply(2)).add(next_img)
                # Convert lambda to a smoothing factor (scale down)
                smoothing_factor = ee.Number(lambda_param).divide(1000)
                # Update current image: curr - factor * penalty
                smoothed = current_img.subtract(penalty.multiply(smoothing_factor)) #.reproject(crs=projection,scale=scale)
                # Preserve timestamp, cast to original type in downstream mapping
                return smoothed.copyProperties(current_img, ['system:time_start'])

            # Apply smoothing to each pixel sequence
            smoothed_list = zipped.map(smooth_images)
            # Rebuild an ImageCollection of smoothed results
            return ee.ImageCollection.fromImages(smoothed_list)

        # Build a list of iteration numbers (not used inside but drives count)
        iteration_list = ee.List.sequence(1, max_iterations)
        # Iteratively apply smoothing, starting from the original collection
        final_collection = ee.ImageCollection(iteration_list.iterate(smooth_iteration, collection))
        
        # After smoothing, cast each image to Short to reduce storage
        def cast_bands_to_short(image):
            # Get the name of the single band
            band_to_cast = image.bandNames().get(0)
            # Cast to Short and preserve all metadata
            return image.select([band_to_cast]).toShort().copyProperties(image, image.propertyNames()) #.reproject(crs=projection,scale=scale)

        return final_collection.map(cast_bands_to_short)

    # If empty, return empty; otherwise perform smoothing
    smoothed_collection = ee.ImageCollection(ee.Algorithms.If(
        collection_size.gt(0),
        do_smoothing(collection_size),
        ee.List([])
    ))

    # Apply a valid_mask if provided
    if valid_mask is not None:
        return smoothed_collection.map(lambda image: image.updateMask(valid_mask))
    
    return smoothed_collection


def get_maximum_clean_smooth_server(deseasonal_collection: ee.ImageCollection, whittaker_collection: ee.ImageCollection, valid_mask=None):
    """
    Combines two collections by taking the point-wise maximum of corresponding images.

    Parameters:
    - deseasonal_collection (ee.ImageCollection): image collection of deseasonalised images.
    - whittaker_collection (ee.ImageCollection): image collection of smoothed images.
    - valid_mask (ee.Image): optional image mask to apply.

    Returns:
    - ee.ImageCollection of max(deseasonal, whittaker) images, preserving timestamps.
    """
    # Convert collections to lists to align images by index
    deseasonal_list = deseasonal_collection.toList(deseasonal_collection.size())
    whittaker_list = whittaker_collection.toList(whittaker_collection.size())
    zipped = deseasonal_list.zip(whittaker_list)

    def combine_and_max(element):
        # Unpack paired images
        img1 = ee.Image(ee.List(element).get(0))
        img2 = ee.Image(ee.List(element).get(1))
        # Get the pixel-wise maximum and copy properties from an original image
        return img1.max(img2).copyProperties(img1, ['system:time_start'])

    # Map over the zipped list to compute the maximum for each pair
    max_list = zipped.map(combine_and_max)
    # Convert the list of images back to an Image Collection
    max_collection = ee.ImageCollection.fromImages(max_list)

    # Apply a valid_mask if provided
    if valid_mask is not None:
        return max_collection.map(lambda img: img.updateMask(valid_mask))
    
    return max_collection


def difference_between_clean_smooth_server(deseasonal_collection: ee.ImageCollection, whittaker_collection: ee.ImageCollection, geometry: ee.Geometry, valid_mask=None):
    """
    Computes absolute differences between two collections and finds their max difference.

    Parameters:
    - deseasonal_collection (ee.ImageCollection): Image collection of deseasonalised images
    - whittaker_collection (ee.ImageCollection): Image collection of smoothed images
    - geometry (ee.Geometry): region over which to reduce
    - valid_mask (ee.Image): optional mask to apply to all outputs

    Returns:
    - ee.ImageCollection of |whittaker - deseasonal| images.
    - ee.Number of the maximum difference over the region.
    """
    # Find image collection scale
    scale = deseasonal_collection.first().projection().nominalScale()

    # Ensure both collections have the same size
    size = deseasonal_collection.size()

    def do_diff(s):
        # Align collections by index and compute absolute difference
        zipped = deseasonal_collection.toList(s).zip(whittaker_collection.toList(s))
        def compute_difference(element):
            img1 = ee.Image(ee.List(element).get(0))
            img2 = ee.Image(ee.List(element).get(1))
            return img2.subtract(img1).abs().copyProperties(img1, ['system:time_start'])
        
        return ee.ImageCollection.fromImages(zipped.map(compute_difference))

    # Build the difference collection or empty if no images
    difference_collection = ee.ImageCollection(ee.Algorithms.If(size.gt(0), do_diff(size), ee.List([])))

    # reduction = difference_collection.max().reduceRegion(
    #     reducer=ee.Reducer.max(),
    #     geometry=difference_collection.geometry(),
    #     scale=scale,
    #     maxPixels=1e13,
    #     bestEffort=True
    # )
    #print('Reduction dictionary:', reduction.getInfo()) # rrr computation timing out here (could be because of using get info a lot before?)

    # Compute the maximum difference value over the region
    d_max = ee.Image(ee.Algorithms.If(
        size.gt(0),
        # reduceRegion returns a dictionary; we extract the max value
        difference_collection.max().reduceRegion(
            reducer=ee.Reducer.max(),
            geometry=geometry,
            scale=scale,
            maxPixels=1e13,
            bestEffort=True
            ).values().get(0),
        0 # Fallback value
    ))

    # Apply a valid_mask if provided
    if valid_mask is not None:
        difference_collection = difference_collection.map(lambda img: img.updateMask(valid_mask))
    
    return difference_collection, d_max


def calc_weights_server(difference_collection: ee.ImageCollection, d_max: ee.Number, valid_mask=None):
    """
    Converts differences to weights in [0,1], where positive differences get weight=1,
    and negative differences get weight = (d_max - |diff|)/d_max.

    Parameters:
    - difference_collection (ee.ImageCollection): an image collection of differences between 
                            smoothed and deseasonalised collections
    - d_max (ee.Number): the maximum difference value.
    - valid_mask (ee.Image): optional mask to apply to all outputs

    Returns:
    - ee.ImageCollection of weights with timestamps preserved
    """
    # Ensure d_max is an ee.Number
    d_max_server = ee.Number(d_max)

    def calculate_weights(img):
        # Broadcast d_max to an image
        d_max_img = ee.Image.constant(d_max_server)
        # Condition: diff > 0
        condition = img.gt(0)
        abs_diff = img.abs()
        # weight = 1 if positive; else (d_max - |diff|)/d_max
        weight_when_false = d_max_img.subtract(abs_diff).divide(d_max_img)
        weights_img = ee.Image.where(condition, ee.Image(1), weight_when_false)

        return weights_img.copyProperties(img, ['system:time_start'])

    # Map the weight calculation over the difference collection
    weights_collection = difference_collection.map(calculate_weights)

    # Apply a valid_mask if provided
    if valid_mask:
        return weights_collection.map(lambda img: img.updateMask(valid_mask))
    
    return weights_collection


def ee_savgol_coeffs(window_length: int, polyorder: int):
    """
    Computes Savitzky-Golay filter coefficients. This function replicates the core logic 
    of scipy.signal.savgol_coeffs using ee.Array and ee.Matrix objects to perform 
    the least-squares polynomial fit.

    Parameters:
    - window_length (int): The length of the filter window. Must be an odd integer
    - polyorder (int): The order of the polynomial to fit

    Returns:
    - ee.Array: A 1D array of the Savitzky-Golay coefficients
    """
    if polyorder >= window_length:
        raise ValueError("polyorder must be less than window_length.")
    if window_length % 2 == 0:
        raise ValueError("window_length must be an odd number.")

    # Create the Vandermonde-like matrix
    half_window = (window_length - 1) // 2
    x = ee.List.sequence(-half_window, half_window)

    def F(i):
        return x.map(lambda x_val: ee.Number(x_val).pow(i))
    
    A = ee.Array(ee.List.sequence(0, polyorder).map(F)).transpose()

    # Calculate the coefficients using the pseudo-inverse
    # Coeffs = (A'A)^-1 * A'
    A_transpose = A.matrixTranspose()
    pinv = A_transpose.matrixMultiply(A).matrixInverse().matrixMultiply(A_transpose)

    # The first row of the pseudo-inverse contains the coefficients for the central point.
    # Slice the first row (as a 2D array) and project it to a 1D array.
    return pinv.slice(0, 0, 1).project([1])


def iterative_savgol_smoothing(image_collection: ee.ImageCollection, weights_collection: ee.ImageCollection, window_length: int, polyorder: int, max_iterations: int =10, valid_mask=None):
    """
    Performs iterative Savitzky-Golay smoothing on a time series of images,
    weighting residuals at each step to refine the fit.

    Parameters:
    - image_collection (ee.ImageCollection): a collection of images to fit with Savitzky-Golay
    - weights_collection (ee.ImageCollection): a collection of weights for each image in the time series
    - window_length (int): the length of the Savitzky-Golay filter window (must be odd)
    - polyorder (int): the order of the polynomial to fit (must be less than window_length)
    - max_iterations (int): maximum number of iterations to refine the fit (default is 10)
    - valid_mask (ee.Image): optional mask to apply to all outputs

    Returns:
    - ee.ImageCollection: An ImageCollection where each image is the result of the iterative Savitzky-Golay smoothing
    """
    # Ensure input and final collections have the same size
    collection_size = image_collection.size()
    
    def do_savgol(size):
        # Stack all original values into a multi-band image
        n0_image = image_collection.toBands()

        # Stack weights into a multi-band image
        weights_image = weights_collection.toBands()

        # Retrieve band names and timestamps for reconstruction
        band_names_from_toBands = n0_image.bandNames()
        times = ee.List(image_collection.aggregate_array('system:time_start'))
        original_band_names_list = image_collection.first().bandNames()

        # Compute Savitzky-Golay coefficients once
        coeffs = ee_savgol_coeffs(window_length, polyorder)

        # Build a window_length × 1 fixed kernel with these coefficients
        kernel = ee.Kernel.fixed(window_length, 1, ee.List([coeffs.toList()]))

        # Initialize iterative state: raw values and a large initial error
        initial_state = {'nk_image': n0_image, 'fk': ee.Image(1e30), 'fk_minus_1': ee.Image(1e30)}

        # Define one iteration of reweighted smoothing
        def iteration_step(_, state):
            state = ee.Dictionary(state)
            # Extract current fit stack
            nk_image = ee.Image(state.get('nk_image'))
            n_fit_image = nk_image.convolve(kernel)
            # Enforce monotonicity: ensure fit >= n0
            nk_new_image = n_fit_image.max(n0_image)
            # Compute weighted error = |updated - n0| * weights
            error_image = nk_new_image.subtract(n0_image).abs().multiply(weights_image)
            # Summarize error across bands
            fk_new = error_image.reduce(ee.Reducer.sum())
            # Return updated state
            return {'nk_image': nk_new_image, 'fk': fk_new, 'fk_minus_1': state.get('fk')}

        # Run the iterative smoothing
        final_state = ee.List.sequence(1, max_iterations).iterate(iteration_step, initial_state)
        final_nk_image = ee.Image(ee.Dictionary(final_state).get('nk_image'))

        # Reconstruct an ImageCollection from the final stacked result
        def map_over_bands(band_name):
            index = band_names_from_toBands.indexOf(band_name)
            time = times.get(index)
            # Select the smoothed band, rename, and set time
            return final_nk_image.select([ee.String(band_name)]).rename(original_band_names_list).set('system:time_start', time)
        
        return ee.ImageCollection.fromImages(band_names_from_toBands.map(map_over_bands))

    # Conditionally apply smoothing if collection non-empty
    final_collection = ee.ImageCollection(ee.Algorithms.If(collection_size.gt(0), do_savgol(collection_size), ee.List([])))
    
    # Apply valid_mask if provided
    if valid_mask is not None:
        return final_collection.map(lambda image: image.updateMask(valid_mask))
    
    return final_collection


def theil_sen_conover(ic: ee.ImageCollection, band_name: str ='EVI'):
    """
    Compute the Theil-Sen slope and Conover intercept for a time series, given an image collection 
    and the band to estimate from.

    Paramteres:
    - ic (ee.ImageCollection): a collection of images with a single band named 'band_name' and timestamp property 'system:time_start'
    - band_name (str): the name of the band to treat as y in the time series (default is 'EVI')
    
    Returns:
    - ee.Image: an image with two bands:
        - 'slope'     — Sen's slope (Theil-Sen estimator)
        - 'intercept' — Conover intercept (median(y) - slope*median(x))
    """
    # Find scale of image collection
    scale = ic.first().projection().nominalScale()

    # Ensure the final collection is in the same projection and scale as the input
    proj = ic.first().projection().atScale(scale)

    # Get the reference date for the time series
    reference = ee.Date('1970-01-01')

    # Convert each image’s timestamp into a 't' band expressed in fractional years
    def add_time_band(img):
        # Compute fractional years since 'reference as an Image
        years = img.date().difference(reference, 'year')
        # Wrap the numeric value into an Image, name it 't'
        t_img = ee.Image.constant(years).rename('t').toFloat()
        # Return an image with [y_band, t]
        return img.select(band_name).addBands(t_img)
    
    ts = ic.map(add_time_band)

    # Reduce the collection with the built-in Sen’s slope reducer
    # It expects inputs [t, y] and returns [slope, offset]
    reduced = ts.select(['t', band_name]).reduce(ee.Reducer.sensSlope())

    # The two output bands come back as the first and second bands of 'reduced'
    slope = reduced.select('slope')
    intercept = reduced.select('offset').rename('intercept') # Rename to 'intercept'

    return ee.Image.cat([slope, intercept]).setDefaultProjection(proj).toFloat() # cast to float for homogeneity


def mann_kendall_test(processed_collection: ee.ImageCollection, theil_sen_img: ee.Image, band_name: str, tau_thresh: float =0.2, p_thresh: float =0.05):
    """
    Classify statistical significance of Theil-Sen slope and Conover intercept
    using Mann-Kendall test on the processed image collection.

    Parameters:
    - processed_collection (ee.ImageCollection): Processed image collection with a 'system:time_start' property.
    - theil_sen_img (ee.Image): Image with 'slope' and 'intercept' bands computed over the full collection.
    - band_name (str): The name of the band in the original collection to analyze.
    - tau_thresh (float): Threshold for Kendall's τ to classify greening/browning (default is 0.2).
    - p_thresh (float): Threshold for p-value to classify significance (default is 0.05).

    Returns:
    - ee.Image: An image with bands:
        'slope', 'intercept', 'tau', 'p_value' and a valid 'system:time_start' property.
    """
    # Get scale from image collection
    scale = processed_collection.first().projection().nominalScale()

    # Add a time band to each image in the collection
    ref = ee.Date('1970-01-01')
    def add_time(img):
        t = img.date().difference(ref, 'year')
        return (img.select(band_name).float().addBands(ee.Image.constant(t).rename('t').float())) # cast to float for homogeneity
    
    ts = processed_collection.map(add_time)
    ts = ts.map(lambda img: (img.select(['t', band_name]).toFloat().addBands(img.mask())))

    # Get the Theil-Sen slope and intercept from the provided image
    slope = theil_sen_img.select('slope').float() # cast to float for homogeneity
    intercept = theil_sen_img.select('intercept').float() # cast to float for homogeneity

    # Compute Kendall's tau and cast to float for homogeneity
    kend = ts.select(['t', band_name]).reduce(ee.Reducer.kendallsCorrelation(2)).toFloat()
    tau = kend.select([0]).rename('tau').toFloat()

    # Sample size
    n = ts.select(band_name).reduce(ee.Reducer.count()).rename('n')

    # Z statistic and p‐value using normal approximation
    Z = tau.multiply(3).multiply(n.multiply(n.subtract(1)).divide(ee.Image.constant(2)
                   .multiply(n.multiply(2).add(5))).sqrt()).rename('Z')
    sqrt2 = math.sqrt(2)
    phi = (Z.abs().divide(ee.Image.constant(sqrt2)).erf().add(1).multiply(0.5))
    p = ee.Image.constant(2).multiply(ee.Image.constant(1).subtract(phi)).rename('p_value')

    # Significance masks
    slope_significant = slope.mask().And(tau.gt(tau_thresh)).And(p.lt(p_thresh)).rename('slope_significant')
    intercept_significant = intercept.mask().And(tau.gt(tau_thresh)).And(p.lt(p_thresh)).rename('intercept_significant')
    
    # Add significance masks to the slope and intercept images
    slope = slope.updateMask(slope_significant).rename('slope')
    intercept = intercept.updateMask(intercept_significant).rename('intercept')
    
    # Add tau and p-value to the output image
    tau = tau.updateMask(slope_significant).rename('tau')
    p = p.updateMask(slope_significant).rename('p_value')

    # Get a valid timestamp for the output
    first_time = processed_collection.first().get('system:time_start')

    # Force correct projection and scale
    return (ee.Image.cat([slope, intercept, tau, p])
        .setDefaultProjection(slope.projection().atScale(scale))
        .set('system:time_start', first_time).toFloat()) # cast to float for homogeneity


def relative_evi_change(trend_img: ee.Image, series_length, truncated_collection: ee.ImageCollection):
    """
    Calculate relative EVI change (delta EVI) from a Theil-Sen trend image for pixels 
    that are classified as statistically significant by Mann-Kendall test.

    Parameters:
    - trend_img (ee.Image): Image with 'slope', 'intercept', and 'trend' bands.
    - series_length (int or ee.Number): Original number of time steps (L).
    - truncated_collection (ee.ImageCollection): ImageCollection after seasonal decomposition (length M).

    Returns:
    - ee.Image: An image of relative EVI change (delta EVI) with the following properties:
        - band 'delta_evi' clamped to ±200%
        - a valid numeric 'system:time_start'
    """
    # Get scale from the truncated_collection
    scale = truncated_collection.first().projection().nominalScale()

    # Unpack the relevant bands
    slope = trend_img.select('slope')
    intercept = trend_img.select('intercept')

    # Compute number dropped at start: T = L − M
    L = ee.Number(series_length)
    M = ee.Number(truncated_collection.size())
    T = L.subtract(M)

    # Extrapolate “initial EVI” denominator, clamp tiny values
    denom = intercept.subtract(slope.multiply(T))
    eps = 1e-6
    denom = denom.where(denom.abs().lt(eps), denom.multiply(eps).divide(denom.abs()))

    # Numerator & raw delta EVI
    num = slope.multiply(L.subtract(1))
    raw = num.divide(denom.abs())

    # Mask pixels with delta EVI ±200%
    #raw = raw.updateMask(raw.gte(-200).And(raw.lte(200))).rename('delta_evi')

    # Return with projection + valid time_start
    return (raw.setDefaultProjection(trend_img.projection().atScale(scale))
        .set('system:time_start', trend_img.get('system:time_start')).toFloat())


def colour_map(change_image: ee.Image, roi: ee.Geometry, min: float, max: float, band: str = 'EVI'):
    """
    Creates an interactive colour map of the change in band (percentage) in the region of interest, clamped to min and max values.

    Parameters:
    - change_image (ee.Image): Image with the change in the specified band.
    - roi (ee.Geometry): Region of interest to display the map.
    - min (float): Minimum value for the colour scale.
    - max (float): Maximum value for the colour scale.
    - band (str): Name of the band to visualise (default is 'EVI').

    Returns:
    - folium.Map: An interactive map with the specified band visualized.
    """
    # Make sure min and max are valid
    if min == max:
        raise ValueError("Minimum and maximum values cannot be equal.")
    if min > max:
        raise Warning("Minimum value must be less than maximum value. Reversing values.")
        min, max = max, min

    def get_palette(min, max):
        # 256 is the total number of colors in the palette
        n = 256
        # Fraction of palette below zero
        zero_idx = int(round((0 - min) / (max - min) * (n - 1)))

        # build red→yellow ramp
        reds = [colors.rgb2hex(c) for c in np.linspace(colors.to_rgba('red'), colors.to_rgba('yellow'), zero_idx+1)]

        # build light→dark green ramp
        greens = [colors.rgb2hex(c) for c in np.linspace(colors.to_rgba('yellow'), colors.to_rgba('green'), n-zero_idx)]

        # Combine the two parts of the palette
        palette = reds + greens

        return palette
    
    # Generate the palette
    palette = get_palette(min, max)

    # Define parameters for map
    vis_params = {
        'min':   min,
        'max':   max,
        'palette': palette
    }

    # Add layer title
    layer_title = f'Change in {band} (%)'

    # Colour bar label
    colourbar_label = f'{band} Change (%)'

    # Create the map centered on the ROI
    Map = geemap.Map(center=[roi.centroid(maxError=10).getInfo()['coordinates'][1], roi.centroid(maxError=10).getInfo()['coordinates'][0]], zoom=6)
    Map.addLayer(change_image, vis_params, layer_title)
    Map.add_colorbar(vis_params, label=colourbar_label)

    return Map


def export_map_to_gee(image: ee.Image, roi: ee.Geometry, asset_folder: str, dx: float =1.0, dy: float =1.0):
    """
    Exports an image as tiles to Google Earth Engine Asset.
    
    Parameters:
    - image (ee.Image): The image to export.
    - roi (ee.Geometry): The region to export.
    - asset_folder (str): The folder in GEE Assets where the tiles will be stored.
    - dx (float): The width of each tile in degrees (default is 1.0).
    - dy (float): The height of each tile in degrees (default is 1.0).
    """
    # Compute the bounding‐box and tile counts
    bounds = roi.bounds()
    coords = ee.List(bounds.coordinates().get(0))

    # Extract bounding box coordinates
    xmin = ee.Number(ee.List(coords.get(0)).get(0))
    ymin = ee.Number(ee.List(coords.get(0)).get(1))
    xmax = ee.Number(ee.List(coords.get(2)).get(0))
    ymax = ee.Number(ee.List(coords.get(2)).get(1))

    xcount = xmax.subtract(xmin).divide(dx).ceil()
    ycount = ymax.subtract(ymin).divide(dy).ceil()
    
    # Build the tiling FeatureCollection
    def _make_tile(i):
        i = ee.Number(i)
        xi = i.mod(xcount)
        yi = i.divide(xcount).floor()

        x0 = xmin.add(xi.multiply(dx))
        y0 = ymin.add(yi.multiply(dy))
        x1 = x0.add(dx)
        y1 = y0.add(dy)

        geom = ee.Geometry.Rectangle([x0, y0, x1, y1])
        tile_id = x0.format('%.3f').cat('_').cat(y0.format('%.3f'))
        return ee.Feature(geom).set('tile_id', tile_id)
    
    count = xcount.multiply(ycount).toInt()
    tiles = ee.FeatureCollection(ee.List.sequence(0, count.subtract(1)).map(_make_tile)).filterBounds(roi)

    # Define the scale for export
    scale = image.projection().nominalScale().getInfo()  # Get the scale in meters

    # Export each tile
    def export_tile(feature,i):
        tile_geom = feature.geometry()

        task = ee.batch.Export.image.toAsset(
            image=image.clip(tile_geom),
            description=ee.String('export_delta_evi_').cat(str(i)).getInfo(),
            assetId=ee.String(asset_folder).cat('/delta_evi_image_').cat(str(i)).getInfo(),
            region=tile_geom,
            scale=scale,
            maxPixels=1e13
        )
        task.start()

    # Loop over each tile and start the export task
    tile_list = tiles.toList(tiles.size())
    for i in range(tiles.size().getInfo()):
        export_tile(ee.Feature(tile_list.get(i)),i)
        print(f"Exporting tile {i+1}/{tiles.size().getInfo()}...")
        if i==range(tiles.size().getInfo())[-1]:
            print("All tiles have been exported successfully.")


def get_KG_polygons(roi=None, code=5):
    """
    Returns polygon representing the Köppen-Geiger climate zone of choice
    If roi is provided, only intersection of climate zone and the geometry is returned.

    Parameters:
    - roi (ee.Geometry, optional): Region of interest to clip the Köppen-Geiger polygon.
    - code (int, optional): Code for Köppen-Geiger zone to get to include. Default is 5 (BSk).
    
    Returns:
      ee.Geometry: Polygon representing the specified Köppen-Geiger climate zone.
    """
    # Load the global Köppen–Geiger raster (5m resolution, 1986–2010)
    kg = ee.Image('users/fsn1995/Global_19862010_KG_5m')

    # Mask to keep only code given
    mask = kg.eq(code)
    masked = kg.updateMask(mask)

    # If an ROI is provided, clip the masked image to it
    if roi is not None:
        masked = masked.clip(roi)

    # Vectorize within ROI (or full extent if roi is None)
    vectors = masked.reduceToVectors(
        geometry=roi or kg.geometry(),
        geometryType='polygon',
        labelProperty='class',
        reducer=ee.Reducer.countEvery(),
        eightConnected=False,
        maxPixels=1e13
    )
    return vectors.geometry()


def get_KG_outside_GS(roi: ee.Geometry, GS: ee.Geometry, code=5):
    """ 
    Returns polygons representing the Köppen-Geiger climate zone of choice subtracted by 
    the polygon of the Greening Strip (GS).

    Parameters:
    - roi (ee.Geometry): Region of interest to clip the Köppen-Geiger polygon.
    - GS (ee.Geometry): Polygon of the Greening Strip.
    - code (int): Code for Köppen-Geiger zone to use. Default is 5 (BSk).

    Returns:
    - ee.Geometry: Polygon representing the specified Köppen-Geiger climate zone outside the Greening Strip.
    """
    # Get the Köppen-Geiger polygon for the specified code
    kg_polygon = get_KG_polygons(roi, code=code)

    # Subtract the Greening Strip polygon from the Köppen-Geiger polygon
    outside_kg = kg_polygon.difference(GS, maxError=10) # 10m error

    return outside_kg


def get_distribution(image: ee.Image, roi: ee.Geometry, band_name:str ='delta_evi', title_region:str = 'the Region of Interest', factor:int = 20):
    """
    Returns a histogram of sampled values (by increasing scale to reduce pixel count) from 
    the specified band of an image, in a  region of interest.

    Parameters:
    - image (ee.Image): Image containing the band to analyse (made for relative EVI change image).
    - roi (ee.Geometry): Region of interest to sample.
    - band_name (str): Name of the band to sample (default is 'delta_evi').
    - title_region (str): Name of region of interest for the histogram plot title (default is 'Region of Interest').
    - factor (int): Factor to increase the scale of sampling (default is 20, which reduces pixel count by 20x).

    Returns:
    - None: Displays a histogram plot of the sampled values.
    """
    # Get image scale
    scale = image.projection().nominalScale().getInfo()

    # Create a histogram from the sampled values
    hist_dict = image.reduceRegion(
        reducer=ee.Reducer.histogram(minBucketWidth=5),
        geometry=roi,
        scale=scale * factor,         # Larger scale reduces pixel count
        maxPixels=1e13
    ).getInfo()

    # Extract the histogram data
    hist_data = hist_dict[band_name]
    bucket_means = hist_data["bucketMeans"]
    counts = hist_data["histogram"]

    # Convert count to density
    counts = np.array(counts)
    total = counts.sum()
    density = counts / total

    # Plot the histogram
    plt.figure(figsize=(10,6))
    plt.bar(bucket_means, density, width=5)
    plt.xlabel('Change in EVI (delta EVI)')
    plt.ylabel('Density')
    plt.title('Histogram of Relative Change in EVI for ' + title_region)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()


def processing_pipeline(image_collection: ee.ImageCollection, roi: ee.Geometry, band_name: str ='EVI', period: int =23, lamb1:int =10, lamb2:int =2, window:int =9, poly:int =6, debug:bool =False):
    """
    Given an image collection, this function calls the entire processing pipeline and returns two images of relative change,
    with and without statistically significant pixels.
    The pipeline includes:
    1. Masking pixels with less than 29.3% valid data.
    2. Interpolating missing temporal values using linear interpolation.
    3. Deseasonalising the time series using a moving-window convolution for trend and seasonal means.
    4. Smoothing the time series using Whittaker smoothing.
    5. Calculating the upper envelope using weights and Savitzky-Golay iterative smoothing.
    6. Resmoothing the collection with Whittaker smoothing.
    7. Finding the overall trend with Theil-Sen slope and Conover intercept.
    8. Evaluating statistical significance of results via Mann-Kendall test.
    9. Calculating relative EVI change.

    Parameters:
    - image_collection (ee.ImageCollection): An image collection of single-band images with 'system:time_start'.
    - roi (ee.Geometry): Region of interest for processing.
    - band_name (str): The name of the band to process (default is 'EVI').
    - period (int): Period for seasonal decomposition (default is 23).
    - lamb1 (int): Lambda parameter for the first Whittaker smoothing (default is 10).
    - lamb2 (int): Lambda parameter for the second Whittaker smoothing (default is 2).
    - window (int): Window length for Savitzky-Golay smoothing (default is 9).
    - poly (int): Polynomial order for Savitzky-Golay smoothing (default is 6).
    - debug (bool): If True, prints debug information (default is False).
    
    Returns:
    - ee.Image: An image of relative EVI change for all pixels.
    - ee.Image: An image of relative EVI change for statistically significant pixels only.
    """

    # Mask pixels with less than 29.3% valid data
    clean_collection, valid_mask = cleaning_collection(image_collection)

    if debug:
        print('Cleaned collection size:', clean_collection.size().getInfo())
        print(clean_collection.geometry().getInfo())

    # Interpolate missing temporal values using linear interpolation
    interpolated_collection = interpolate_missing_points(clean_collection, band_name=band_name, valid_mask=valid_mask)
    
    if debug:
        print('Interpolated collection size:', interpolated_collection.size().getInfo())
        print(interpolated_collection.geometry().getInfo())

    # Deseasonalise the time series
    deseasonalised_collection = remove_seasonal_component(interpolated_collection, period=period, valid_mask=valid_mask)

    if debug:
        print('Deseasonalised collection size:', deseasonalised_collection.size().getInfo())
        print(deseasonalised_collection.first().getInfo())
        print(deseasonalised_collection.geometry().getInfo())

    # Smooth the time series using Whittaker smoothing
    whittaker_collection = whittaker_smoothing(deseasonalised_collection, lambda_param=lamb1, max_iterations=3, valid_mask=valid_mask)
    
    if debug:
        print('Whittaker smoothed collection size:', whittaker_collection.size().getInfo())
        print(whittaker_collection.geometry().getInfo())

    # Find maximum between deseasonalised and smooth collections
    max_collection = get_maximum_clean_smooth_server(deseasonalised_collection, whittaker_collection, valid_mask=valid_mask)
    
    # Calculate the absolute difference between deseasonalised and smoothed collections
    difference_collection, d_max = difference_between_clean_smooth_server(deseasonalised_collection, whittaker_collection, roi, valid_mask=valid_mask)
    
    if debug:
        print('Difference collection size:', difference_collection.size().getInfo())
        print('Maximum difference value:', d_max.getInfo())
    
    # Calculate weights based on the differences
    weights_collection = calc_weights_server(difference_collection, d_max, valid_mask)

    if debug:
        print('Weights collection size:', weights_collection.size().getInfo())

    # Perform iterative Savitzky-Golay smoothing
    sav_gol_collection = iterative_savgol_smoothing(whittaker_collection, weights_collection, window_length=window, polyorder=poly, max_iterations=30, valid_mask=valid_mask)

    if debug:
        print('Savitzky-Golay smoothed collection size:', sav_gol_collection.size().getInfo())

    # Resmooth collection with Whittaker smoothing
    whittaker_collection_2 = whittaker_smoothing(sav_gol_collection, lambda_param=lamb2, max_iterations=3, valid_mask=valid_mask)

    if debug:
        print('Second Whittaker smoothed collection size:', whittaker_collection_2.size().getInfo())

    # Calculate Theil-Sen slope and Conover intercept
    theil_sen_image = theil_sen_conover(whittaker_collection_2, band_name=band_name)

    # Perform Mann-Kendall test to evaluate significance
    mann_kendall_tested_image = mann_kendall_test(whittaker_collection_2, theil_sen_image, band_name=band_name)

    if debug:
        print('Theil-Sen image type:', type(theil_sen_image))
        print('Theil-Sen band names:', theil_sen_image.bandNames().getInfo())

        print('Mann-Kendall image type:', type(mann_kendall_tested_image))
        print('Mann-Kendall band names:', mann_kendall_tested_image.bandNames().getInfo())

    # Calculate relative EVI change
    change_image_all = relative_evi_change(theil_sen_image.clip(roi), clean_collection.size(), whittaker_collection_2)
    change_image_ss = relative_evi_change(mann_kendall_tested_image.clip(roi), clean_collection.size(), whittaker_collection_2)

    return change_image_all, change_image_ss, whittaker_collection_2


def histogram_sampling_mean_collection(image_collection: ee.ImageCollection, band_name: str, region: ee.Geometry, factor:int = 1, hist_max_bins:int = 256):
    """
    Compute the mean value of a specified band across an image collection using histogram statistics.
    This function processes each image in the collection to compute the spatial mean value of a specified band.
    It uses histogram statistics to derive the mean value, which is then represented as a 1x1 pixel image.
    The resulting collection will contain spatial mean time series images for the specified band.
    
    Parameters:
    - image_collection (ee.ImageCollection): The input image collection to process.
    - band_name (str): The name of the band for which to compute the mean.
    - region (ee.Geometry): The region to constrain the analysis.
    - factor (int): The factor by which to scale the mean value (default is 1).
    - hist_max_bins (int): The number of histogram bins to use for the reduction (default is 256).
    
    Returns:
    - ee.ImageCollection of 1x1 images containing the mean values.
    """
    # Define the reducer: histogram
    histogram_reducer = ee.Reducer.histogram(maxBuckets=hist_max_bins)

    # Define the scale for the reduction
    scale = image_collection.first().projection().nominalScale()

    def image_to_1px(image):
        # Reduce the image to get histogram dictionary
        stats = image.reduceRegion(
            reducer=histogram_reducer,
            geometry=region,
            scale=scale.multiply(ee.Number(factor)),
            maxPixels=1e13
        )
        hist_dict = ee.Dictionary(stats.get(band_name))
        
        # Extract histogram properties
        bucketMeans = ee.List(hist_dict.get('bucketMeans'))
        counts = ee.List(hist_dict.get('histogram'))
        
        # Compute sum(counts)
        total_count = ee.Number(counts.reduce(ee.Reducer.sum()))
        
        # Compute sum(count * bucketMean)
        weighted_sums = bucketMeans.zip(counts).map(
            lambda pair: ee.Number(ee.List(pair).get(0)).multiply(ee.List(pair).get(1)))
        sum_weighted = ee.Number(ee.List(weighted_sums).reduce(ee.Reducer.sum()))
        
        # Compute the mean
        mean_value = sum_weighted.divide(total_count)
        
        # Create a constant image with the mean value
        one_px_image = ee.Image.constant(mean_value).rename(band_name)
        
        # Force the projection and location to be 1 pixel
        one_px_image = one_px_image.setDefaultProjection(
            crs='EPSG:4326',
            scale=scale
        ).clip(ee.Geometry.Point([0,0]).buffer(scale.divide(ee.Number(2))))
        
        # Propagate original metadata if desired
        one_px_image = one_px_image.copyProperties(image)
        one_px_image = one_px_image.set('system:time_start', image.get('system:time_start'))
        
        return one_px_image

    # Map over the collection
    mean_images = image_collection.map(image_to_1px)
    return mean_images


def compute_cross_correlation(col1, col2):
    """
    Compute the cross-correlation coefficient between two aligned 1-pixel ImageCollections.
    Automatically uses the first band in each image.
    
    Parameters:
    - col1 (ee.ImageCollection): First ImageCollection.
    - col2 (ee.ImageCollection): Second ImageCollection.
    
    Returns:
    - ee.Number: The cross-correlation coefficient.
    """
    def get_first_band_value(img):
        band_name = ee.Image(img).bandNames().get(0)
        return ee.Image(img).reduceRegion(
            reducer=ee.Reducer.first(),
            geometry=None,
            scale=1,
            maxPixels=1e13
        ).get(band_name)
    
    # Reduce to arrays of values
    array1 = col1.toList(col1.size()).map(get_first_band_value)
    array2 = col2.toList(col2.size()).map(get_first_band_value)

    # Convert to ee.Array
    arr1 = ee.Array(array1)
    arr2 = ee.Array(array2)
    
    # Compute means as scalars
    mean1 = arr1.reduce('mean', [0]).get([0])
    mean2 = arr2.reduce('mean', [0]).get([0])
    
    # Center arrays (broadcast scalar mean)
    centered1 = arr1.subtract(mean1)
    centered2 = arr2.subtract(mean2)
    
    # Compute N = length - 1 as scalar
    n_minus_1 = arr1.length().get([0]).subtract(1)
    
    # Covariance numerator
    cov_numerator = centered1.multiply(centered2).reduce('sum', [0]).get([0])
    cov = cov_numerator.divide(n_minus_1)
    
    # Standard deviations
    var1 = centered1.multiply(centered1).reduce('sum', [0]).get([0]).divide(n_minus_1)
    var2 = centered2.multiply(centered2).reduce('sum', [0]).get([0]).divide(n_minus_1)
    
    std1 = var1.sqrt()
    std2 = var2.sqrt()
    
    # Correlation
    corr = cov.divide(std1.multiply(std2))
    
    return corr


def compute_climate_mean_collection(image_collection, climate_drive, geometry=None, start_year=2000, end_year=2020):
    """
    Creates an ImageCollection of 1-pixel images representing the mean value
    of the specified climate driver over a geometry, matching dates of the input collection.

    Parameters:
    - image_collection (ee.ImageCollection): Input images with dates.
    - climate_drive (str): 'precipitation', 'sst', or 'co2'.
    - geometry (ee.Geometry, optional): Region to compute mean over (required for precipitation and sst).
    - start_year (int): Start year for the climate data (default is 2000).
    - end_year (int): End year for the climate data (default is 2020).

    Returns:
    - ee.ImageCollection: Collection of images with mean climate values.
    """
    allowed_drives = ['precipitation', 'sst', 'co2']
    if climate_drive not in allowed_drives:
        raise ValueError(f"climate_drive must be one of {allowed_drives}")

    # CO2 special handling
    if climate_drive == 'co2':
        url = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"
        df = pd.read_csv(
            url,
            comment='#',
            skiprows=1
        )

        # Filter numeric years
        df = df[df['year'].astype(str).str.isnumeric()]
        df['year'] = df['year'].astype(int)

        # Create datetime column
        df['date'] = pd.to_datetime(
            df['year'].astype(str) + '-' + df['month'].astype(str).str.zfill(2)
        )

        # Filter to year >=2000 and <=2020
        df = df[(df['year'] >= start_year) & (df['year'] <= end_year)]

        # Use deseasonalized CO2
        df_co2 = df[['date', 'deseasonalized']].rename(columns={'deseasonalized': 'co2_ppm'})

        # Convert to EE Images with geometry
        images = []
        for rec in df_co2.to_dict('records'):
            date = ee.Date(str(rec['date'].date()))
            img = (
                ee.Image.constant(rec['co2_ppm'])
                .rename('co2')
                .clip(ee.Geometry.Rectangle([-180, -90, 180, 90])) # bound geometry
                .set('system:time_start', date.millis())
            )
            images.append(img)

        return ee.ImageCollection(images)

    # For precipitation and sst
    if geometry is None:
        raise ValueError("geometry must be provided for precipitation and sst.")

    datasets = {
        'precipitation': ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation'),
        'sst': ee.ImageCollection('NOAA/CDR/OISST/V2').select('sst')
    }
    climate_collection = datasets[climate_drive]

    def map_function(img):
        time_start = img.get('system:time_start')
        date = ee.Date(ee.Algorithms.If(
            ee.Algorithms.IsEqual(time_start, None),
            ee.Date('2000-01-01'),
            time_start
        ))

        # Start and end of month
        start_of_month = ee.Date.fromYMD(date.get('year'), date.get('month'), 1)
        end_of_month = start_of_month.advance(1, 'month')

        # Filter climate images
        filtered = climate_collection.filterDate(start_of_month, end_of_month)

        def make_image(_):
            mean_value = filtered.mean().reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=1000,
                bestEffort=True,
                maxPixels=1e13
            ).values().get(0)

            return (
                ee.Image.constant(mean_value)
                .rename(climate_drive)
                .clip(ee.Geometry.Rectangle([-180, -90, 180, 90]))
                .set('system:time_start', date.millis())
            )

        return ee.Algorithms.If(filtered.size().gt(0), make_image(0), None)

    # Map over the collection
    result = image_collection.map(map_function, dropNulls=True)
    return result


def plot_two_collections_dual_axes(ic1, ic2, label1, label2, title):
    """
    Plots the time series of pixel values for two ImageCollections,
    assuming each Image has exactly one pixel (or you just want the pixel at (0,0)).
    """
    def extract_time_series(ic):
        # Get the band name
        band = ee.Image(ic.first()).bandNames().get(0)
        
        # Filter out images missing system:time_start
        ic = ic.filter(ee.Filter.notNull(['system:time_start']))
        
        def map_fn(img):
            date = ee.Date(img.get('system:time_start'))
            # Get the value of the pixel (here, upper-left corner)
            val = img.sample(
                region=ee.Geometry.Point([0,0]),
                scale=1,
                numPixels=1
            ).first().get(band)
            return ee.Feature(None, {
                'date': date.format('YYYY-MM-dd'),
                'value': val
            })
        
        fc = ic.map(map_fn)
        
        # Download to client
        features = fc.getInfo()['features']
        
        rows = []
        for f in features:
            props = f['properties']
            date_str = props.get('date')
            val = props.get('value')
            if date_str is not None and val is not None:
                rows.append({'date': date_str, 'value': val})
        
        if not rows:
            raise ValueError("No valid data rows found. Check your collections.")
        
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        return df

    # Extract both time series
    df1 = extract_time_series(ic1)
    df2 = extract_time_series(ic2)

    # Plot
    fig, ax1 = plt.subplots(figsize=(15,4))

    color1 = 'tab:red'
    ax1.set_xlabel('Date')
    ax1.set_ylabel(label1, color=color1)
    ax1.plot(df1['date'], df1['value'], color=color1, label=label1)
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = 'tab:blue'
    ax2.set_ylabel(label2, color=color2)
    ax2.plot(df2['date'], df2['value'], color=color2, label=label2)
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.title(title)
    fig.tight_layout()
    plt.show()

############################################### Debugging functions ####################################################
def _get_pixel_polygon_from_roi(image, region, scale=250, method='first'):
    """
    Get a pixel-sized polygon geometry from a region of interest (for debugging purposes).

    Parameters:
    - image (ee.Image): The image to sample from (must cover the region).
    - region (ee.Geometry): The region to sample a pixel from.
    - scale (int): Resolution in meters (default 250m).
    - method (str): Sampling method: 'first', 'random', or 'center'.

    Returns:
    - ee.Geometry.Polygon: Polygon geometry of a pixel footprint.
    """
    if method == 'center':
        centroid = region.centroid()
        center_point = ee.Geometry.Point(centroid.coordinates())
    else:
        samples = image.sample(region=region, scale=scale, numPixels=1, geometries=True)
        if method == 'random':
            sample = samples.randomColumn('random').sort('random').first()
        elif method == 'first':
            sample = samples.first()
        else:
            raise ValueError("Method must be one of: 'first', 'random', 'center'.")
        center_point = ee.Feature(sample).geometry()

    # Create a square polygon around the center_point with side length = scale
    half_scale = scale / 2

    # Buffer in meters won't necessarily create a perfect pixel footprint due to projection distortions,
    # so create a rectangle using offsets instead:
    coords = center_point.coordinates()
    lon = ee.Number(coords.get(0))
    lat = ee.Number(coords.get(1))

    # Calculate the corners by offsetting lon/lat by half_scale in meters.
    # Earth Engine's projection units are in degrees for lat/lon, so convert meters to degrees roughly.
    # This is approximate and works better near the equator.

    # Approximate degrees per meter at the latitude:
    meters_per_degree = 111320  # rough avg meters per degree longitude at equator
    delta_deg = half_scale / meters_per_degree

    # Construct square polygon coordinates in lon/lat
    polygon_coords = ee.List([
        [lon.subtract(delta_deg), lat.subtract(delta_deg)],
        [lon.subtract(delta_deg), lat.add(delta_deg)],
        [lon.add(delta_deg), lat.add(delta_deg)],
        [lon.add(delta_deg), lat.subtract(delta_deg)],
        [lon.subtract(delta_deg), lat.subtract(delta_deg)]  # close polygon
    ])

    pixel_polygon = ee.Geometry.Polygon(polygon_coords)

    return pixel_polygon