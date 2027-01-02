import LegoCV

var image = try Mat(rows: 32, cols: 48)
try CV.rectangle(&image, rec: Rect(x: 8, y: 6, width: 21, height: 13), color: Scalar(255), thickness: -1)

let found = try CV.findContours(image, mode: .external, method: .approxSimple)
for contour in found.contours {
  let bounds = try CV.boundingRect(contour)
  print(try CV.contourArea(contour), try CV.arcLength(contour, closed: true), bounds.width, bounds.height)
}

var corners = try CV.goodFeaturesToTrack(image, maxCorners: 12, qualityLevel: 0.02, minDistance: 4)
if corners.isEmpty {
  print("No corners found")
} else {
  try CV.cornerSubPix(image, corners: &corners, winSize: Size(width: 3, height: 3),
                      zeroZone: Size(width: -1, height: -1),
                      criteria: TermCriteria(type: [.count, .eps], maxCount: 20, epsilon: 0.01))
  print(corners.rows)
}

let levels = try CV.calcHist([image], channels: [0], mask: Mat(), histSize: [2], ranges: [0, 256])
let projected = try CV.calcBackProject([image], channels: [0], hist: levels, ranges: [0, 256], scale: 0.1)
print(try levels.elements(as: Float.self), try CV.minMaxLoc(projected).maxVal)
