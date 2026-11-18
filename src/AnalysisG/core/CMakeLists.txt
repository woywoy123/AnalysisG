cmake_language(CALL cybuild core core structs "")
cmake_language(CALL cybuild core core notification ctypecasting;ctools)
cmake_language(CALL cybuild core core tools ctypecasting;structs)
cmake_language(CALL cybuild core core meta cnotification)
cmake_language(CALL cybuild core core io cmeta;cnotification)
cmake_language(CALL cybuild core core plotting ctools;cnotification)

cmake_language(CALL cybuild core core particle_template cstructs)
cmake_language(CALL cybuild core core event_template cparticle_template)
cmake_language(CALL cybuild core core selection_template cevent_template)
cmake_language(CALL cybuild core core graph_template cevent_template)
cmake_language(CALL cybuild core core model_template cgraph_template)
cmake_language(CALL cybuild core core metric_template cmetric_template)
cmake_language(CALL cybuild core core lossfx "")

cmake_language(CALL cybuild core core analysis canalysis)

file(INSTALL __init__.pxd DESTINATION . )
file(INSTALL __init__.py  DESTINATION . )
