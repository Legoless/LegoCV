# viz3d_private.hpp includes highgui.hpp, which also includes videoio.hpp.
target_include_directories(opencv_ptcloud PRIVATE
    "${OpenCV_SOURCE_DIR}/modules/highgui/include"
    "${OpenCV_SOURCE_DIR}/modules/videoio/include")

string(REPLACE "," ";" requested "${BUILD_LIST}")
list(SORT requested)
if(NOT "${OPENCV_MODULES_BUILD_ST}" STREQUAL "${requested}")
    message(FATAL_ERROR "Unexpected OpenCV modules: ${OPENCV_MODULES_BUILD_ST}")
endif()
foreach(dep zlib libjpeg-turbo libpng libwebp libtiff libprotobuf libharfbuzz ocv.3rdparty.avfoundation)
    if(NOT TARGET ${dep})
        message(FATAL_ERROR "Missing dependency: ${dep}")
    endif()
endforeach()
if(NOT HAVE_LAPACK OR NOT LAPACK_IMPL STREQUAL "LAPACK/Apple")
    message(FATAL_ERROR "Expected LAPACK from Apple Accelerate")
endif()

# OpenCV embeds two generated strings that bypass Clang's -ffile-prefix-map.
# Keep the feature report, but omit tool paths and flags containing local paths.
set(report "${OPENCV_MODULE_opencv_core_BINARY_DIR}/version_string.inc")
file(READ "${report}" info)
string(REGEX REPLACE "[^\n]*/[^ /\n]+/[^\n]*\n" "" info "${info}")
file(WRITE "${report}" "${info}")

# A distributed library has no local samples build tree to search.
set(data_config "${OPENCV_CONFIG_FILE_INCLUDE_DIR}/opencv_data_config.hpp")
file(READ "${data_config}" data)
string(REPLACE "${CMAKE_BINARY_DIR}" "/opencv/build" data "${data}")
file(WRITE "${data_config}" "${data}")
