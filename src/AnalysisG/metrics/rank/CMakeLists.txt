set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_rank" "metric::dtypes::rank" dtypes)
target_link_libraries(metric_dtypes_rank PUBLIC ctools metric::dtypes::enums)


