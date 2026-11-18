add_subdirectory(dtypes)
add_subdirectory(utils)
add_subdirectory(pagerank)

file(INSTALL __init__.pxd DESTINATION . )
file(INSTALL __init__.py  DESTINATION . )

