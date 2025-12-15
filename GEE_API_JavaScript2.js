var mosaic = ee.ImageCollection([image, image2, image3, image4, image5, image6, image7, image8, image9, image10, image11, image12, image13, image14, image15, image16, image17, image18, image19, image20, image21, image22, image23, image24, image25, image26, image27, image28, image29, image30, image31, image32, image33, image34, image35, image36, image37, image38, image39, image40, image41, image42, image43, image44, image45, image46, image47, image48, image49, image50, image51, image52, image53, image54, image55, image56, image57, image58, image59, image60, image61, image62, image63, image64, image65, image66, image67, image68, image69, image70, image71, image72, image73, image74, image75, image76, image77, image78, image79, image80, image81, image82, image83, image84, image85,image86, image87, image88, image89, image90, image91]).mosaic()

/**
 * Linearly interpolate between two hex colors.
 * @param {string} c1  e.g. '#ff0000'
 * @param {string} c2  e.g. '#00ff00'
 * @param {number} t   0..1
 * @return {string}    Hex color
 */
function lerpColor(c1, c2, t) {
  // strip ‘#’
  c1 = c1.charAt(0) === '#' ? c1.substr(1) : c1;
  c2 = c2.charAt(0) === '#' ? c2.substr(1) : c2;
  // parse
  var r1 = parseInt(c1.substr(0,2), 16),
      g1 = parseInt(c1.substr(2,2), 16),
      b1 = parseInt(c1.substr(4,2), 16);
  var r2 = parseInt(c2.substr(0,2), 16),
      g2 = parseInt(c2.substr(2,2), 16),
      b2 = parseInt(c2.substr(4,2), 16);
  // interp
  var r = Math.round(r1 + (r2 - r1) * t),
      g = Math.round(g1 + (g2 - g1) * t),
      b = Math.round(b1 + (b2 - b1) * t);
  // to hex + zero-pad
  function toHex(v) {
    var h = v.toString(16);
    return (h.length === 1) ? '0' + h : h;
  }
  return '#' + toHex(r) + toHex(g) + toHex(b);
}

/**
 * Builds a 256-color palette: red→yellow up to zero, then yellow→green.
 * @param {number} min  data minimum
 * @param {number} max  data maximum
 * @return {string[]}   256-element hex palette
 */
function getPalette(min, max) {
  var n = 256;
  // zero’s index in [0..255]
  var zeroIdx = Math.round((0 - min) / (max - min) * (n - 1));
  var palette = [];
  
  // red→yellow for 0..zeroIdx
  for (var i = 0; i <= zeroIdx; i++) {
    var t = (zeroIdx === 0) ? 0 : i / zeroIdx;
    palette.push(lerpColor('#ff0000', '#ffff00', t));
  }
  // yellow→green for zeroIdx+1..255
  var upperCount = n - zeroIdx - 1;
  for (var j = 0; j < upperCount; j++) {
    var t2 = (upperCount === 0) ? 0 : j / upperCount;
    palette.push(lerpColor('#ffff00', '#008f00', t2));
  }
  
  return palette;
}

// Your palette-generating code (from before)
function lerpColor(c1, c2, t) {
  c1 = c1.charAt(0) === '#' ? c1.substr(1) : c1;
  c2 = c2.charAt(0) === '#' ? c2.substr(1) : c2;
  var r1 = parseInt(c1.substr(0,2), 16),
      g1 = parseInt(c1.substr(2,2), 16),
      b1 = parseInt(c1.substr(4,2), 16);
  var r2 = parseInt(c2.substr(0,2), 16),
      g2 = parseInt(c2.substr(2,2), 16),
      b2 = parseInt(c2.substr(4,2), 16);
  var r = Math.round(r1 + (r2 - r1) * t),
      g = Math.round(g1 + (g2 - g1) * t),
      b = Math.round(b1 + (b2 - b1) * t);
  function toHex(v) {
    var h = v.toString(16);
    return (h.length === 1) ? '0' + h : h;
  }
  return '#' + toHex(r) + toHex(g) + toHex(b);
}

function getPalette(min, max) {
  var n = 256;
  var zeroIdx = Math.round((0 - min) / (max - min) * (n - 1));
  var palette = [];
  for (var i = 0; i <= zeroIdx; i++) {
    var t = zeroIdx === 0 ? 0 : i / zeroIdx;
    palette.push(lerpColor('#ff0000', '#ffff00', t));
  }
  var upperCount = n - zeroIdx - 1;
  for (var j = 0; j < upperCount; j++) {
    var t2 = upperCount === 0 ? 0 : j / upperCount;
    palette.push(lerpColor('#ffff00', '#008f00', t2));
  }
  return palette;
}

// Example data range and palette
var minVal = -10, maxVal = 60;
var palette = getPalette(minVal, maxVal);

// Build a 1×256 px gradient image (horizontal ramp from 0 to 1)
var lonLat = ee.Image.pixelLonLat().select('longitude');
var ramp = lonLat.unitScale(0, 1).multiply(ee.Image.constant(1))
            .visualize({min: 0, max: 1, palette: palette});

// Create a thumbnail of that ramp as our colorbar
var colorbarThumb = ui.Thumbnail({
  image: ramp,
  params: {
    bbox: [0, 0, 1, 0.1],      // x0,y0,x1,y1 in ramp-space
    dimensions: '256x10',      // width x height in pixels
    format: 'png'
  },
  style: {
    padding: '1px',
    stretch: 'horizontal'
  }
});

// Create a legend panel
var legend = ui.Panel({
  style: {
    position: 'bottom-left',
    padding: '8px 15px'
  }
});

// Title
legend.add(ui.Label({
  value: 'Relative Change',
  style: {fontWeight: 'bold', margin: '0 0 4px 0'}
}));

// Add the colorbar
legend.add(colorbarThumb);

// Add min/max labels under the bar
var labels = ui.Panel({
  layout: ui.Panel.Layout.flow('horizontal'),
  style: {margin: '4px 0 0 0'}
});
labels.add(ui.Label(minVal.toString(), {margin: '0 0 5px 0'}));
labels.add(ui.Label((minVal + maxVal) / 2 + '', {margin: '0 auto'}));
labels.add(ui.Label(maxVal.toString(), {margin: '0 5px 0 0'}));
legend.add(labels);


var visRwg = {
  min: minVal,
  max: maxVal,
  palette: palette
};

Map.centerObject(mosaic, 8);
Map.addLayer(mosaic.select(0),visRwg, 'Mosaic')
Map.add(legend);

var mapInfo = mosaic.getMap(visRwg);
print(mapInfo);