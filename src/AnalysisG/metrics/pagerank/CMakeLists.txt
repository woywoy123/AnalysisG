set(SOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/pagerank.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/definitions.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/filtering.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/fetching.cxx
)

add_library(cmpagerank STATIC ${SOURCE_FILES})
target_include_directories(cmpagerank PRIVATE include/metrics)
target_include_directories(cmpagerank PUBLIC include)
target_link_libraries(cmpagerank 
    PUBLIC 
        cmetric_template 
        cmetric_dtypes
        cvisuals_th1f
        cutils

)

target_compile_options(cmpagerank PRIVATE -fPIC)
target_compile_options(cmpagerank PRIVATE -Wall -pedantic -Wextra)

cmake_language(CALL cybuild "metrics/pagerank" "metrics" mpagerank "")
