set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_pairing" "metric::dtypes::pairing" dtypes)
target_link_libraries(metric_dtypes_pairing PUBLIC ctools cmetric_template metric::dtypes::enums metric::dtypes::rank)


