set(YOLO_PLATFORM_SOURCE src/platform/windows/Platform.cpp)
get_filename_component(deps_default "${PROJECT_SOURCE_DIR}/../YoloROCmPulse-deps/windows-x64" ABSOLUTE)
set(YOLO_WINDOWS_DEPS "${deps_default}" CACHE PATH "Windows x64 dependency directory")
set(ROCM_ROOT "${YOLO_WINDOWS_DEPS}/rocm-sdk-${YOLO_ROCM_VERSION}" CACHE PATH "Windows ROCm SDK root")
set(YOLO_CPP_ROOT "${YOLO_WINDOWS_DEPS}/cpp/Library" CACHE PATH "OpenCV, yaml-cpp, libzip and curl prefix")
set(CMAKE_CXX_COMPILER "${ROCM_ROOT}/lib/llvm/bin/clang++.exe" CACHE FILEPATH "AMD Clang C++ driver")
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(ENV{PATH} "${ROCM_ROOT}/bin;${ROCM_ROOT}/lib/llvm/bin;${YOLO_CPP_ROOT}/bin;$ENV{PATH}")

# Import library names carry the locked OpenCV version on Windows.
string(REPLACE "." "" YOLO_OPENCV_SUFFIX "${YOLO_OPENCV_VERSION}")
set(YOLO_HIP_PATH_FLAGS "--rocm-path=${ROCM_ROOT}" "--hip-path=${ROCM_ROOT}"
                        "--hip-device-lib-path=${ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
configure_file("${CMAKE_CURRENT_LIST_DIR}/WindowsEnvironment.ps1.in"
               "${PROJECT_BINARY_DIR}/WindowsEnvironment.ps1" @ONLY)

function(yolo_configure_platform target)
  if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
     OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    message(FATAL_ERROR "Use the x64 VS 2022 environment with Ninja and AMD clang++.exe")
  endif()
  target_compile_definitions(${target} PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(${target} PRIVATE shell32)
endfunction()

function(yolo_configure_runtime target)
  target_link_options(${target} PRIVATE -fuse-ld=lld)
endfunction()
