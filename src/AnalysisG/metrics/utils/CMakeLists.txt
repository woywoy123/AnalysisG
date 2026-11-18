set(SOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/base.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/pagerank.cxx
)

add_library(cutils STATIC ${SOURCE_FILES})
target_include_directories(cutils PRIVATE include/utils)
target_include_directories(cutils PUBLIC include)
target_link_libraries(cutils 
    PUBLIC 
        cmetric_template 
        cmetric_dtypes
)

target_compile_options(cutils PRIVATE -fPIC)
target_compile_options(cutils PRIVATE -Wall -pedantic -Wextra)

cmake_language(CALL cybuild "metrics/utils" "metrics" utils "")

