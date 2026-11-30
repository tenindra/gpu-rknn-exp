# Test data: small point sets checked in as .pts text files in tests/data,
# named <source>_fac_n<F>_s<S>.pts and <source>_usr_n<U>_s<S>.pts. The
# uniform_* sets are frozen fixtures from another sampler, which
# tools/gen_dataset.py does not reproduce; the farcorner_* sets come from
# tests/make_farcorner.py. Their .rtree files are
# NOT checked in (a binary format that changes with the code): the
# build_test_trees fixture builds them into ${CMAKE_CURRENT_BINARY_DIR}/data
# with rknn-build-rtree before any test runs, and the tests read that
# directory, pairing every same-source facility and user file
# (test::rtree_pairs). Test trees use a fixed small fanout so that tiny
# sets still have several levels; it is not an experiment parameter. The
# build_test_trees_pointer fixture builds the same sets as pointer-based
# R*-trees (rknn-build-rtree --pointer) into
# ${CMAKE_CURRENT_BINARY_DIR}/data_pointer, a directory of their own so that
# they pair only with each other.
# Tests exit 77 -> reported as skipped when there is no data. No test needs
# OptiX; the CUDA tests exist only when RKNN_BUILD_CUDA is on.

set(RKNN_TEST_FANOUT 4)
set(RKNN_TEST_DATA_SRC ${CMAKE_CURRENT_SOURCE_DIR}/data)
set(RKNN_TEST_DATA_BIN ${CMAKE_CURRENT_BINARY_DIR}/data)
set(RKNN_TEST_DATA_POINTER ${CMAKE_CURRENT_BINARY_DIR}/data_pointer)

add_test(NAME build_test_trees
         COMMAND ${CMAKE_COMMAND}
                 -DBUILD_RTREE=$<TARGET_FILE:rknn-build-rtree>
                 -DSRC=${RKNN_TEST_DATA_SRC} -DDST=${RKNN_TEST_DATA_BIN}
                 -DFANOUT=${RKNN_TEST_FANOUT}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/build_test_trees.cmake)
set_tests_properties(build_test_trees PROPERTIES FIXTURES_SETUP test_trees)

add_test(NAME build_test_trees_pointer
         COMMAND ${CMAKE_COMMAND}
                 -DBUILD_RTREE=$<TARGET_FILE:rknn-build-rtree>
                 -DSRC=${RKNN_TEST_DATA_SRC} -DDST=${RKNN_TEST_DATA_POINTER}
                 -DFANOUT=${RKNN_TEST_FANOUT} -DPOINTER=ON
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/build_test_trees.cmake)
set_tests_properties(build_test_trees_pointer PROPERTIES FIXTURES_SETUP test_trees_pointer)

if(RKNN_BUILD_CUDA)
  add_executable(test_pruner_soundness test_pruner_soundness.cpp)
  target_link_libraries(test_pruner_soundness PRIVATE rknn_prune)
  add_test(NAME pruner_soundness COMMAND test_pruner_soundness ${RKNN_TEST_DATA_BIN})
  # The pruners walk the facility tree, so they are checked on the pointer
  # trees too.
  add_test(NAME pruner_soundness_pointer COMMAND test_pruner_soundness ${RKNN_TEST_DATA_POINTER})
  set_tests_properties(pruner_soundness_pointer PROPERTIES
                       FIXTURES_REQUIRED test_trees_pointer SKIP_RETURN_CODE 77)

  add_executable(test_scan_cuda test_scan_cuda.cpp)
  target_link_libraries(test_scan_cuda PRIVATE rknn_scan)
  add_test(NAME scan_cuda_vs_cpu COMMAND test_scan_cuda ${RKNN_TEST_DATA_BIN})

  set_tests_properties(pruner_soundness scan_cuda_vs_cpu PROPERTIES
                       FIXTURES_REQUIRED test_trees SKIP_RETURN_CODE 77)
endif()

add_executable(test_cpu_methods test_cpu_methods.cpp)
target_link_libraries(test_cpu_methods PRIVATE rknn_cpu_methods)
add_test(NAME cpu_methods_vs_cpu COMMAND test_cpu_methods ${RKNN_TEST_DATA_BIN})
# The CPU methods walk both trees and have no referee in the binary, so
# they are checked on the pointer trees too.
add_test(NAME cpu_methods_vs_cpu_pointer COMMAND test_cpu_methods ${RKNN_TEST_DATA_POINTER})
set_tests_properties(cpu_methods_vs_cpu_pointer PROPERTIES
                     FIXTURES_REQUIRED test_trees_pointer SKIP_RETURN_CODE 77)

# rt-infzone's sector test emulates in 64-bit pieces what zone_device.h does
# in __int128, which nvcc --optix-ir rejects; this holds the two together.
add_executable(test_zone_cross test_zone_cross.cpp)
target_link_libraries(test_zone_cross PRIVATE rknn_core)
add_test(NAME zone_cross COMMAND test_zone_cross ${RKNN_TEST_DATA_BIN})

set_tests_properties(cpu_methods_vs_cpu zone_cross PROPERTIES
                     FIXTURES_REQUIRED test_trees SKIP_RETURN_CODE 77)

# The sampling behind every dataset, pinned: gen_dataset rests only on
# random.Random(seed).random(), which Python guarantees, and this fails
# loudly if that ever stops reproducing (tools/test_gen_dataset.py).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME dataset_sampling
           COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/test_gen_dataset.py)
endif()
