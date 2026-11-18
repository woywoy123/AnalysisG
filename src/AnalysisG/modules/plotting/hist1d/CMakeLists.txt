set(HEADER_FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/visual/TH1F.h)
set(SOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/utils.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/params.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/operators.cxx
)

add_library(cvisuals_th1f STATIC ${SOURCE_FILES})
target_include_directories(cvisuals_th1f PRIVATE include/visual)
target_include_directories(cvisuals_th1f PUBLIC include)
target_link_libraries(cvisuals_th1f      PUBLIC cvisuals)
target_compile_options(cvisuals_th1f     PRIVATE -fPIC -Wshadow)
