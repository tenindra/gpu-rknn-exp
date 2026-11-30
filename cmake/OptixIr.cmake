# Build-time OptiX IR compilation and embedding.
#
#   rknn_add_optix_ir(<target> <name> <source.cu>)
#       nvcc --optix-ir <source.cu> -> <name>.optixir -> <name>.cpp (byte array),
#       added to <target>. <name> must be a C identifier.
#   rknn_write_ir_table(<target>)
#       generates rknn::embedded_ir(name) (src/optix/embedded_ir.h) over every
#       module added to <target>. Call once, after the last rknn_add_optix_ir.

# One flag set for every device program. --use_fast_math follows
# RKNN_FAST_MATH (CMakeLists.txt), which also governs the CUDA kernels.
# Off by default: fast-math may reassociate, contract or round in ways that
# break a conservative floating-point bound (src/core/tolerance.h); the
# directed-rounding intrinsics behind the ray length are unaffected either way.
set(RKNN_OPTIX_IR_FLAGS -std=c++17 -O3)
if(RKNN_FAST_MATH)
  list(APPEND RKNN_OPTIX_IR_FLAGS --use_fast_math)
endif()
# The same host compiler as the CUDA kernels (CMAKE_CUDA_HOST_COMPILER or
# CUDAHOSTCXX), when one is set; nvcc's default otherwise, as for them.
if(CMAKE_CUDA_HOST_COMPILER)
  list(APPEND RKNN_OPTIX_IR_FLAGS -ccbin ${CMAKE_CUDA_HOST_COMPILER})
endif()

function(rknn_add_optix_ir target name source)
  set(out_dir ${CMAKE_BINARY_DIR}/optixir)
  set(ir  ${out_dir}/${name}.optixir)
  set(cpp ${out_dir}/${name}.cpp)
  # Any header may reach a device program; rebuilding all IR on a header
  # change is cheap compared with a stale module.
  file(GLOB_RECURSE header_deps CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/src/*.h)

  add_custom_command(
    OUTPUT ${ir}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${out_dir}
    COMMAND ${CMAKE_CUDA_COMPILER} --optix-ir ${RKNN_OPTIX_IR_FLAGS}
            -I${OptiX_INCLUDE_DIR} -I${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR}/${source} -o ${ir}
    DEPENDS ${PROJECT_SOURCE_DIR}/${source} ${header_deps}
    COMMENT "OptiX IR ${name}"
    COMMAND_EXPAND_LISTS VERBATIM)

  add_custom_command(
    OUTPUT ${cpp}
    COMMAND ${CMAKE_COMMAND} -DIN=${ir} -DOUT=${cpp} -DSYMBOL=${name}
            -P ${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake
    DEPENDS ${ir} ${PROJECT_SOURCE_DIR}/cmake/EmbedFile.cmake
    VERBATIM)

  target_sources(${target} PRIVATE ${cpp})
  set_property(TARGET ${target} APPEND PROPERTY RKNN_OPTIX_IR_NAMES ${name})
endfunction()

function(rknn_write_ir_table target)
  get_property(names TARGET ${target} PROPERTY RKNN_OPTIX_IR_NAMES)
  set(RKNN_IR_DECLS "")
  set(RKNN_IR_ROWS "")
  foreach(n IN LISTS names)
    string(APPEND RKNN_IR_DECLS
      "extern const unsigned char rknn_ir_${n}[];\n"
      "extern const std::size_t rknn_ir_${n}_size;\n")
    string(APPEND RKNN_IR_ROWS
      "        {\"${n}\", {rknn_ir_${n}, rknn_ir_${n}_size}},\n")
  endforeach()
  configure_file(${PROJECT_SOURCE_DIR}/cmake/embedded_ir_table.cpp.in
                 ${CMAKE_BINARY_DIR}/optixir/embedded_ir_table.cpp @ONLY)
  target_sources(${target} PRIVATE ${CMAKE_BINARY_DIR}/optixir/embedded_ir_table.cpp)
endfunction()
