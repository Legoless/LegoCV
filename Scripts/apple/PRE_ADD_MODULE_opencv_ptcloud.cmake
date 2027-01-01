# OpenCV 5.1 requires highgui only for the viz3d window API, excluded below
# by the module source hook. Keep the rest of ptcloud in the dependency graph.
list(REMOVE_ITEM ADD_MODULE_ARGN opencv_highgui)
