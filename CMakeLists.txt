cmake_minimum_required(VERSION 3.20)
project(YoloTrainROCm LANGUAGES NONE)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(YOLO_BACKEND ROCm CACHE STRING "GPU backend")
set_property(CACHE YOLO_BACKEND PROPERTY STRINGS ROCm)
if(NOT YOLO_BACKEND STREQUAL "ROCm")
  message(FATAL_ERROR "Unsupported GPU backend: ${YOLO_BACKEND}")
endif()

# Select exactly one OS adapter and its toolchain before CMake identifies the compiler.
if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
  message(FATAL_ERROR "Unsupported system: ${CMAKE_SYSTEM_NAME}")
endif()
include(cmake/DependencyVersions.cmake)
include(cmake/${CMAKE_SYSTEM_NAME}.cmake)
enable_language(CXX)
# Fetch the platform thread flags needed by the trainer's batch prefetch.
find_package(Threads REQUIRED)

add_library(yolo_platform STATIC ${YOLO_PLATFORM_SOURCE})
target_include_directories(yolo_platform PUBLIC "${PROJECT_SOURCE_DIR}/src")
yolo_configure_platform(yolo_platform)

yolo_check_dependencies()
include(cmake/Dependencies.cmake)
include(cmake/backends/${YOLO_BACKEND}.cmake)

# Keep host-only code out of HIP device compilation.
add_library(yolo_download STATIC src/io/download.cpp)
target_link_libraries(yolo_download PRIVATE yolo_platform CURL::libcurl)

add_executable(yolo src/main.cpp)
add_executable(gradients EXCLUDE_FROM_ALL tests/gradients.cpp)
foreach(target IN ITEMS yolo gradients)
  target_link_libraries(${target} PRIVATE yolo_platform yolo_backend yolo_yaml)
  yolo_configure_runtime(${target})
endforeach()
target_link_libraries(yolo PRIVATE yolo_download yolo_image yolo_zip Threads::Threads)
target_link_libraries(gradients PRIVATE yolo_image)

install(TARGETS yolo RUNTIME DESTINATION bin)
if(NOT CMAKE_INSTALL_PREFIX STREQUAL PROJECT_SOURCE_DIR)
  install(DIRECTORY configs DESTINATION .)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(platform_tests tests/platform.cpp)
  target_link_libraries(platform_tests PRIVATE yolo_platform)
  add_test(NAME platform_paths COMMAND platform_tests "argument with spaces")
  add_executable(loader_tests tests/loader.cpp)
  target_link_libraries(loader_tests PRIVATE yolo_platform Threads::Threads)
  add_test(NAME image_loader COMMAND loader_tests)
  set_tests_properties(image_loader PROPERTIES TIMEOUT 20)
endif()
