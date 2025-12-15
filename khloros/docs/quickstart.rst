Quickstart
==========

Here's a minimal example to get you started:

.. code-block:: python

   import khloros as kl

   # 1. Initialise Earth Engine
   kl.initialise_ee('your-google-cloud-project-id')

   # 2. Load an example collection and region
   roi = kl.get_roi_from_kmz('data/region.kmz')
   image_collection = kl.get_collection('MODIS/061/MOD13Q1', roi, '2020-01-01', '2020-12-31', 'EVI')
   
   # 3. Run the full processing pipeline
   change_all, change_ss, processed_collection = kl.processing_pipeline(image_collection, roi, band)

   # 4. Visualise results on an interactive map (relative change for all pixels)
   m = kl.colour_map(change_all, roi, min=-10, max=60) # clipped to -10% and 60% change
   m
