cmake_minimum_required(VERSION 3.26)

set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum supported macOS version" FORCE)

project(mlx_spatial LANGUAGES CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "mlx-spatial currently requires Apple platforms with Metal support")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

set(MLX_SPATIALKIT_METAL_SOURCE
  "${CMAKE_CURRENT_SOURCE_DIR}/native/spatialkit/metal/kernels/texture_bake.metal"
)

find_program(MLX_SPATIALKIT_XCRUN xcrun)
set(MLX_SPATIALKIT_HAS_METAL_TOOLCHAIN FALSE)
if(MLX_SPATIALKIT_XCRUN)
  execute_process(
    COMMAND "${MLX_SPATIALKIT_XCRUN}" -sdk macosx -f metal
    RESULT_VARIABLE MLX_SPATIALKIT_METAL_FIND_RESULT
    OUTPUT_QUIET
    ERROR_QUIET
  )
  execute_process(
    COMMAND "${MLX_SPATIALKIT_XCRUN}" -sdk macosx -f metallib
    RESULT_VARIABLE MLX_SPATIALKIT_METALLIB_FIND_RESULT
    OUTPUT_QUIET
    ERROR_QUIET
  )
  if(MLX_SPATIALKIT_METAL_FIND_RESULT EQUAL 0 AND MLX_SPATIALKIT_METALLIB_FIND_RESULT EQUAL 0)
    execute_process(
      COMMAND "${MLX_SPATIALKIT_XCRUN}" -sdk macosx metal -v
      RESULT_VARIABLE MLX_SPATIALKIT_METAL_VERSION_RESULT
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(MLX_SPATIALKIT_METAL_VERSION_RESULT EQUAL 0)
      set(MLX_SPATIALKIT_HAS_METAL_TOOLCHAIN TRUE)
    endif()
  endif()
endif()

nanobind_add_module(
  _native
  STABLE_ABI
  native/spatialkit/cpp/bindings.cpp
  native/spatialkit/cpp/flexi_dual_grid.cpp
  native/spatialkit/cpp/glb_writer.cpp
  native/spatialkit/cpp/inpaint.cpp
  native/spatialkit/cpp/mesh_cleanup.cpp
  native/spatialkit/cpp/mesh_metrics.cpp
  native/spatialkit/cpp/mlx_qem_topology.cpp
  native/spatialkit/cpp/pixal3d_contracts.cpp
  native/spatialkit/cpp/simplify.cpp
  native/spatialkit/cpp/remesh.cpp
  native/spatialkit/cpp/surface_distance.cpp
  native/spatialkit/cpp/uv_metrics.cpp
  native/spatialkit/cpp/uv_unwrap.cpp
  native/spatialkit/metal/texture_bake.mm
)

target_include_directories(_native PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/native/spatialkit/cpp"
)
target_link_libraries(_native PRIVATE
  "-framework Foundation"
  "-framework Metal"
  "-lz"
)
install(TARGETS _native LIBRARY DESTINATION mlx_spatial/spatialkit)
install(FILES "${MLX_SPATIALKIT_METAL_SOURCE}" DESTINATION mlx_spatial/spatialkit)

if(MLX_SPATIALKIT_HAS_METAL_TOOLCHAIN)
  set(MLX_SPATIALKIT_METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/texture_bake.air")
  set(MLX_SPATIALKIT_METAL_LIB "${CMAKE_CURRENT_BINARY_DIR}/texture_bake.metallib")
  add_custom_command(
    OUTPUT "${MLX_SPATIALKIT_METAL_AIR}"
    COMMAND "${MLX_SPATIALKIT_XCRUN}" -sdk macosx metal
      -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}
      -c "${MLX_SPATIALKIT_METAL_SOURCE}"
      -o "${MLX_SPATIALKIT_METAL_AIR}"
    DEPENDS "${MLX_SPATIALKIT_METAL_SOURCE}"
    COMMENT "Compiling SpatialKit Metal shader texture_bake.metal -> texture_bake.air"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${MLX_SPATIALKIT_METAL_LIB}"
    COMMAND "${MLX_SPATIALKIT_XCRUN}" -sdk macosx metallib
      "${MLX_SPATIALKIT_METAL_AIR}"
      -o "${MLX_SPATIALKIT_METAL_LIB}"
    DEPENDS "${MLX_SPATIALKIT_METAL_AIR}"
    COMMENT "Linking SpatialKit Metal library texture_bake.air -> texture_bake.metallib"
    VERBATIM
  )
  add_custom_target(spatialkit_metallib ALL DEPENDS "${MLX_SPATIALKIT_METAL_LIB}")
  add_dependencies(_native spatialkit_metallib)
  install(FILES "${MLX_SPATIALKIT_METAL_LIB}" OPTIONAL DESTINATION mlx_spatial/spatialkit)
else()
  message(STATUS "Metal Toolchain (xcrun metal/metallib) unavailable; skipping optional texture_bake.metallib precompilation")
endif()
