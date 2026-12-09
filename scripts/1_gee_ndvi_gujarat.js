// =====================================================================
// STEP 1: Google Earth Engine script - Gujarat district-wise NDVI
// Crop: Cotton (Kharif season: June - November)
//
// Kaise chalayein:
//   1. https://code.earthengine.google.com kholo (Google account se login,
//      pehli baar "Register for Earth Engine" - noncommercial/research chuno)
//   2. Yeh poora code paste karo aur "Run" dabao
//   3. Right side "Tasks" tab mein 2 tasks aayenge -> dono par "RUN" dabao
//   4. Dono CSV aapke Google Drive ke "GEE_Gujarat_Cotton" folder mein aa jayengi:
//        - gujarat_ndvi_monthly.csv
//        - gujarat_district_centroids.csv
// =====================================================================

var START_YEAR = 2001;
var END_YEAR   = 2023;
var MONTHS     = [6, 7, 8, 9, 10, 11];   // Jun - Nov (Kharif cotton season)

// ---- 1. Gujarat district boundaries (FAO GAUL 2015, level 2 = district) ----
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM1_NAME', 'Gujarat'))
  .select(['ADM2_NAME', 'ADM2_CODE']);

print('Gujarat districts (GAUL):', districts.size());
print(districts.aggregate_array('ADM2_NAME'));
Map.centerObject(districts, 7);
Map.addLayer(districts, {color: 'red'}, 'Gujarat districts');

// ---- 2. Cropland mask (MODIS Land Cover, IGBP classes 12 & 14) ----
// 12 = Croplands, 14 = Cropland/Natural vegetation mosaic
// Sirf kheti wale pixels ka NDVI lenge, jungle/shehar/paani hata denge
var landcover = ee.ImageCollection('MODIS/061/MCD12Q1')
  .filter(ee.Filter.calendarRange(2005, 2020, 'year'))
  .select('LC_Type1')
  .mode();
var cropMask = landcover.eq(12).or(landcover.eq(14));
Map.addLayer(cropMask.selfMask(), {palette: ['yellow']}, 'Cropland mask', false);

// ---- 3. MODIS NDVI (250 m, 16-day) ----
var modis = ee.ImageCollection('MODIS/061/MOD13Q1');

// Cloud/quality filter: SummaryQA 0 = good, 1 = marginal
function maskQuality(img) {
  var qa = img.select('SummaryQA');
  var good = qa.lte(1);
  return img.select('NDVI').updateMask(good)
            .multiply(0.0001)               // scale factor -> NDVI 0 to 1
            .copyProperties(img, ['system:time_start']);
}
var ndviCol = modis.map(maskQuality);

// ---- 4. Year x Month loop: district-wise mean NDVI ----
var years  = ee.List.sequence(START_YEAR, END_YEAR);
var months = ee.List(MONTHS);

var results = ee.FeatureCollection(years.map(function (y) {
  return ee.FeatureCollection(months.map(function (m) {
    var monthly = ndviCol
      .filter(ee.Filter.calendarRange(y, y, 'year'))
      .filter(ee.Filter.calendarRange(m, m, 'month'))
      .max()                                // max-value composite = less cloud effect
      .updateMask(cropMask)
      .rename('NDVI');

    var stats = monthly.reduceRegions({
      collection: districts,
      reducer: ee.Reducer.mean(),
      scale: 250,
      tileScale: 4
    });

    return stats.map(function (f) {
      return ee.Feature(null, {
        district: f.get('ADM2_NAME'),
        district_code: f.get('ADM2_CODE'),
        year: y,
        month: m,
        ndvi: f.get('mean')
      });
    });
  })).flatten();
})).flatten();

print('Sample rows:', results.limit(10));

// ---- 5. District centroids (weather download ke liye lat/lon) ----
var centroids = districts.map(function (f) {
  var c = f.geometry().centroid(100).coordinates();
  return ee.Feature(null, {
    district: f.get('ADM2_NAME'),
    district_code: f.get('ADM2_CODE'),
    lon: c.get(0),
    lat: c.get(1)
  });
});
print('Centroids:', centroids);

// ---- 6. Export to Google Drive ----
Export.table.toDrive({
  collection: results,
  description: 'gujarat_ndvi_monthly',
  folder: 'GEE_Gujarat_Cotton',
  fileFormat: 'CSV',
  selectors: ['district', 'district_code', 'year', 'month', 'ndvi']
});

Export.table.toDrive({
  collection: centroids,
  description: 'gujarat_district_centroids',
  folder: 'GEE_Gujarat_Cotton',
  fileFormat: 'CSV',
  selectors: ['district', 'district_code', 'lat', 'lon']
});
