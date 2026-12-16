set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx)
cmake_language(CALL cyalias "metric_dtypes_scratch" "metric::dtypes::scratch" dtypes)
target_link_libraries(metric_dtypes_scratch PUBLIC 
        metric::dtypes::pairing 
        metric::dtypes::enums
        metric::dtypes::rank 
        ctools 
)

