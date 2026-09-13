import ee
ee.Initialize(project="graceful-design-508009-g4")
print(ee.Image("COPERNICUS/S5P/OFFL/L3_NO2/20231105T071627_20231107T133025")
        .bandNames().getInfo())