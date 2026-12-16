set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_prank" "metric::dtypes::prank" dtypes)
target_link_libraries(metric_dtypes_prank PRIVATE metric::dtypes::pairing)

