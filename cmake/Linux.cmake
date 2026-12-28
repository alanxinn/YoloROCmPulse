set(YOLO_PLATFORM_SOURCE src/platform/linux/Platform.cpp)

if(NOT ROCM_ROOT)
  set(sdk_root "/opt/rocm-${YOLO_ROCM_VERSION}")
  if(NOT IS_DIRECTORY "${sdk_root}")
    find_program(ROCM_SDK_TOOL rocm-sdk)
    if(ROCM_SDK_TOOL)
      execute_process(COMMAND "${ROCM_SDK_TOOL}" path --root
                      OUTPUT_VARIABLE sdk_root OUTPUT_STRIP_TRAILING_WHITESPACE
                      RESULT_VARIABLE sdk_result)
    endif()
    if(NOT ROCM_SDK_TOOL OR NOT sdk_root OR NOT sdk_result EQUAL 0)
      set(sdk_root /opt/rocm)
    endif()
  endif()
  set(ROCM_ROOT "${sdk_root}" CACHE PATH "Root directory of the ROCm SDK")
endif()

get_filename_component(cpp_default "${PROJECT_SOURCE_DIR}/../YoloROCmPulse-deps/linux-x64/cpp" ABSOLUTE)
if(NOT IS_DIRECTORY "${cpp_default}")
  if(DEFINED ENV{CONDA_PREFIX})
    set(cpp_default "$ENV{CONDA_PREFIX}")
  else()
    set(cpp_default /usr)
  endif()
endif()
set(YOLO_CPP_ROOT "${cpp_default}" CACHE PATH "OpenCV, yaml-cpp, libzip and curl prefix")

if(NOT CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  unset(YOLO_HIPCC CACHE)
  find_program(YOLO_HIPCC hipcc PATHS "${ROCM_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
  set(CMAKE_CXX_COMPILER "${YOLO_HIPCC}" CACHE FILEPATH "HIP C++ compiler")
endif()

function(yolo_configure_platform target)
  target_compile_options(${target} PRIVATE -gline-tables-only)
endfunction()

function(yolo_configure_runtime target)
  target_compile_options(${target} PRIVATE -gline-tables-only)
  set_target_properties(${target} PROPERTIES INSTALL_RPATH
      "${ROCM_ROOT}/lib;${YOLO_CPP_ROOT}/lib")
endfunction()
