#ifndef METRIC_DTYPES_PAGERANK_T_H
#define METRIC_DTYPES_PAGERANK_T_H

#include <templates/particle_template.h>

struct pagerank_t {
    float                               score = 0; 
    std::string*                      hashing = nullptr; 
    std::vector<particle_template*>*  cluster = nullptr; 
}; 

#endif

