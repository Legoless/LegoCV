# OpenCV hides both options on iOS and visionOS. The bundled TIFF sources
# and the SDK's Accelerate framework work on these targets too.
if(IOS OR XROS)
    set(WITH_TIFF ON)
    set(WITH_LAPACK ON)
endif()

if(XROS)
    # OpenCV 5.1.0 recognises only macOS and iOS in filesystem.private.hpp.
    add_compile_definitions(OPENCV_HAVE_FILESYSTEM_SUPPORT=1)
    # Match iOS so enabling file access doesn't also enable DNN plugin searches.
    set(DNN_ENABLE_PLUGINS OFF CACHE BOOL "Allow loading DNN plugins")
endif()
