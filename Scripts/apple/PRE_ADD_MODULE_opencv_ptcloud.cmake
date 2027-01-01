# Only the OpenGL implementation of viz3d calls highgui. With OpenGL off
# the upstream fallback needs the declarations, but no windowing library.
list(REMOVE_ITEM ADD_MODULE_ARGN opencv_highgui)
