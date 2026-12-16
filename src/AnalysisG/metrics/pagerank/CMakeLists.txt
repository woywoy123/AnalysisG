set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_pagerank" "metric::dtypes::pagerank" dtypes)
target_link_libraries(metric_dtypes_pagerank PUBLIC metric::dtypes::pairing)
