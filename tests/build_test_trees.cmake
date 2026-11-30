# Script mode (tests/CMakeLists.txt fixture):
#   cmake -DBUILD_RTREE=<rknn-build-rtree> -DSRC=<dir of .pts> -DDST=<dir>
#         -DFANOUT=<n> [-DPOINTER=ON] -P build_test_trees.cmake
# Builds <DST>/<stem>_fanout<FANOUT>.rtree (with POINTER, the pointer-based
# R*-tree: <stem>_fanout<FANOUT>_ptr.rtree) for every <SRC>/<stem>.pts whose
# tree is missing or older than the point file or builder. Succeeds with
# nothing built when there are no point files: the tests then find no trees
# and report themselves skipped. Fails only on a real builder error.
file(GLOB pts_files "${SRC}/*.pts")
if(NOT pts_files)
  message(STATUS "no .pts files in ${SRC}; tests will be skipped")
  return()
endif()
file(MAKE_DIRECTORY "${DST}")
set(tag "")
set(flags "")
if(POINTER)
  set(tag "_ptr")
  set(flags --pointer)
endif()
foreach(pts IN LISTS pts_files)
  get_filename_component(stem "${pts}" NAME_WE)
  set(out "${DST}/${stem}_fanout${FANOUT}${tag}.rtree")
  if("${pts}" IS_NEWER_THAN "${out}" OR "${BUILD_RTREE}" IS_NEWER_THAN "${out}")
    execute_process(COMMAND "${BUILD_RTREE}" --points "${pts}" --fanout ${FANOUT} ${flags} -o "${out}"
                    RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
      message(FATAL_ERROR "rknn-build-rtree failed on ${pts} (exit ${rc})")
    endif()
  endif()
endforeach()
