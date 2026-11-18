set(HEADER_FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/plotting/line.h)
set(SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/cxx/line.cxx)

add_library(cplotting_line STATIC ${SOURCE_FILES})
target_include_directories(cplotting_line PRIVATE include/plotting)
target_include_directories(cplotting_line PUBLIC include)
target_link_libraries(cplotting_line 
    PUBLIC ctools cstructs cnotification ctypecasting
)
target_compile_options(cplotting_line PRIVATE -fPIC -Wshadow)
