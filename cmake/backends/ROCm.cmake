set(GPU_ARCH gfx1100 CACHE STRING "HIP target architecture")
add_library(yolo_backend INTERFACE)
target_compile_definitions(yolo_backend INTERFACE
    YOLO_BACKEND_HEADER="core/backends/rocm/backend.hpp" __HIP_PLATFORM_AMD__=1)
target_compile_options(yolo_backend INTERFACE
    "SHELL:-x hip" -O2 "--offload-arch=${GPU_ARCH}" ${YOLO_HIP_PATH_FLAGS})
target_link_options(yolo_backend INTERFACE "--offload-arch=${GPU_ARCH}" ${YOLO_HIP_PATH_FLAGS})
if(NOT CMAKE_CXX_COMPILER MATCHES "hipcc(\\.exe)?$")
  target_link_options(yolo_backend INTERFACE --hip-link)
endif()

foreach(header IN ITEMS hip/hip_runtime.h rocblas/rocblas.h miopen/miopen.h)
  if(NOT EXISTS "${ROCM_ROOT}/include/${header}")
    message(FATAL_ERROR "Missing ${header} in ${ROCM_ROOT}/include. Check ROCM_ROOT.")
  endif()
endforeach()
target_include_directories(yolo_backend SYSTEM INTERFACE "${ROCM_ROOT}/include")
foreach(lib IN ITEMS rocblas MIOpen amdhip64)
  unset(YOLO_${lib}_LIBRARY CACHE)
  find_library(YOLO_${lib}_LIBRARY NAMES ${lib} PATHS "${ROCM_ROOT}/lib" "${ROCM_ROOT}/lib64"
               NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(yolo_backend INTERFACE "${YOLO_${lib}_LIBRARY}")
endforeach()
