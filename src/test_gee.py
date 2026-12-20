
import ee

from config import GEE_PROJECT

try:
    ee.Initialize(project=GEE_PROJECT)

    print("Google Earth Engine connected successfully!")

    image = ee.Image("USGS/SRTMGL1_003")

    print("Dataset:", image.getInfo()["id"])

except Exception as e:
    print("Earth Engine connection failed:")
    print(e)
