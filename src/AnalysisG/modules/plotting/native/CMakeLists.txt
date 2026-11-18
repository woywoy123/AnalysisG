set(HEADER_FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/visual/base.h)
set(SOURCE_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/main.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/utils.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/override.cxx
    ${CMAKE_CURRENT_SOURCE_DIR}/cxx/properties.cxx
)

set_target_properties(matplot nodesoup PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(cvisuals STATIC ${SOURCE_FILES})
target_include_directories(cvisuals PRIVATE include/visual)
target_include_directories(cvisuals PUBLIC include)
target_link_libraries(cvisuals 
    PUBLIC 
        ctools cstructs cnotification ctypecasting 
        Matplot++::matplot
)
target_compile_options(cvisuals PRIVATE -fPIC -Wshadow)
