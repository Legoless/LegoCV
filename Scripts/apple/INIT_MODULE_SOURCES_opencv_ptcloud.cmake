# Build and install the same headless header without changing the pinned source.
list(FILTER OPENCV_MODULE_opencv_ptcloud_SOURCES EXCLUDE REGEX "/src/viz3d/")
list(FILTER OPENCV_MODULE_opencv_ptcloud_HEADERS EXCLUDE REGEX "/(ptcloud|viz3d)\\.hpp$")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/opencv2/ptcloud.hpp" header)
string(REPLACE "#include \"opencv2/ptcloud/viz3d.hpp\""
    "// LegoCV omits window APIs from OpenCV's modules/ptcloud/include/opencv2/ptcloud.hpp."
    header "${header}")
string(REPLACE "in the layout cv::viz3d::showGaussianSplats expects, see" "in the layout described by"
    header "${header}")
if(header MATCHES "viz3d")
    message(FATAL_ERROR "ptcloud.hpp still mentions viz3d. Check the upstream header before packaging.")
endif()
set(headless "${CMAKE_CURRENT_BINARY_DIR}/include/opencv2/ptcloud.hpp")
ocv_update_file("${headless}" "${header}")
list(APPEND OPENCV_MODULE_opencv_ptcloud_HEADERS "${headless}")
