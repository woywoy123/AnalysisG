set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_misc" "metric::dtypes::misc" dtypes)
target_link_libraries(metric_dtypes_misc PRIVATE metric::dtypes::pairing)

