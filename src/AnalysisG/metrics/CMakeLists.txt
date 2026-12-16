add_subdirectory(enums)
add_subdirectory(rank)
add_subdirectory(params)
add_subdirectory(pairing)
add_subdirectory(scratch)
add_subdirectory(misc)
add_subdirectory(prank)
add_subdirectory(pagerank)

target_link_libraries(metric_dtypes_pairing PRIVATE metric::dtypes::scratch)

file(INSTALL __init__.pxd DESTINATION . )
file(INSTALL __init__.py  DESTINATION . )

add_library(metric_dtypes INTERFACE)
add_library(metric::dtypes ALIAS metric_dtypes)

target_link_libraries(metric_dtypes INTERFACE 
    metric::dtypes::pagerank metric::dtypes::scratch 
    metric::dtypes::pairing  metric::dtypes::params
    metric::dtypes::enums    metric::dtypes::prank
    metric::dtypes::rank     metric::dtypes::misc
)

