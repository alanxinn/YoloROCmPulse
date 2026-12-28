# Resolve headers and libraries only inside the prefix whose versions were checked.
# Re-resolve paths on configure to avoid cached libraries from another environment.
function(yolo_cpp_library target header)
  set(include_dir "${YOLO_CPP_ROOT}/include")
  if(header MATCHES "^opencv2/")
    set(include_dir "${YOLO_OPENCV_INCLUDE}")
  endif()
  if(NOT EXISTS "${include_dir}/${header}")
    message(FATAL_ERROR "Missing ${header} in ${include_dir}. Check YOLO_CPP_ROOT.")
  endif()
  unset(YOLO_CPP_LIBRARY_LOCATION CACHE)
  find_library(YOLO_CPP_LIBRARY_LOCATION NAMES ${ARGN} PATHS "${YOLO_CPP_ROOT}"
               PATH_SUFFIXES lib lib64 "lib/${CMAKE_LIBRARY_ARCHITECTURE}" NO_DEFAULT_PATH REQUIRED)
  add_library(${target} UNKNOWN IMPORTED)
  set_target_properties(${target} PROPERTIES IMPORTED_LOCATION "${YOLO_CPP_LIBRARY_LOCATION}"
                         INTERFACE_INCLUDE_DIRECTORIES "${include_dir}")
  unset(YOLO_CPP_LIBRARY_LOCATION CACHE)
endfunction()

add_library(yolo_image INTERFACE)
foreach(component IN ITEMS imgcodecs imgproc geometry core)
  yolo_cpp_library(yolo_${component} opencv2/${component}.hpp opencv_${component}${YOLO_OPENCV_SUFFIX})
  target_link_libraries(yolo_image INTERFACE yolo_${component})
endforeach()
yolo_cpp_library(yolo_yaml yaml-cpp/yaml.h yaml-cpp)
yolo_cpp_library(yolo_zip zip.h zip)
yolo_cpp_library(CURL::libcurl curl/curl.h curl libcurl)
