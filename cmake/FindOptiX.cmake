# Finds the OptiX SDK headers. Point it at an SDK with -DOptiX_ROOT=<dir>
# (or the OptiX_ROOT environment variable).
#
# Defines OptiX_FOUND, OptiX_INCLUDE_DIR, OptiX_VERSION and the imported
# target OptiX::OptiX. OptiX itself ships in the NVIDIA driver (libnvoptix,
# loaded by optixInit through dlopen), so there is no library to find.

find_path(OptiX_INCLUDE_DIR NAMES optix.h
  HINTS ${OptiX_ROOT} ENV OptiX_ROOT
  PATH_SUFFIXES include)

if(OptiX_INCLUDE_DIR)
  file(STRINGS "${OptiX_INCLUDE_DIR}/optix.h" _optix_version_line
       REGEX "^#define OPTIX_VERSION [0-9]+")
  string(REGEX MATCH "[0-9]+" _optix_version "${_optix_version_line}")
  math(EXPR _major "${_optix_version} / 10000")
  math(EXPR _minor "(${_optix_version} % 10000) / 100")
  math(EXPR _patch "${_optix_version} % 100")
  set(OptiX_VERSION "${_major}.${_minor}.${_patch}")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OptiX
  REQUIRED_VARS OptiX_INCLUDE_DIR
  VERSION_VAR OptiX_VERSION)

if(OptiX_FOUND AND NOT TARGET OptiX::OptiX)
  add_library(OptiX::OptiX INTERFACE IMPORTED)
  set_target_properties(OptiX::OptiX PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${OptiX_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${CMAKE_DL_LIBS}")
endif()
