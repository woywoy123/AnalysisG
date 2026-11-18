set(SOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/base.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/denums.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/params.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/linking.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/pairing.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/particle.cxx
)

add_library(cmetric_dtypes STATIC ${SOURCE_FILES})
target_include_directories(cmetric_dtypes PRIVATE include/dtypes)
target_include_directories(cmetric_dtypes PUBLIC include)
target_link_libraries(cmetric_dtypes PUBLIC cmetric_template)
target_compile_options(cmetric_dtypes PRIVATE -fPIC)
target_compile_options(cmetric_dtypes PRIVATE -Wall -pedantic -Wextra)
