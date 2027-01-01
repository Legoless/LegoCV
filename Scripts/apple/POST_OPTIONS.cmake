# OpenCV hides both options on iOS and visionOS. The bundled TIFF sources
# and the SDK's Accelerate framework work on these targets too.
if(IOS OR XROS)
    set(WITH_TIFF ON)
    set(WITH_LAPACK ON)
endif()
