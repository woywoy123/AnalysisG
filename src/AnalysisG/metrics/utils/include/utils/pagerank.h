#ifndef METRIC_UTILS_PAGERANK_T_H
#define METRIC_UTILS_PAGERANK_T_H

#include <templates/particle_template.h>
#include <dtypes/particle.h>
#include <dtypes/base.h>
#include <string>
#include <vector>
#include <map>

std::map<std::string, pagerank_t>* pagerank(
    std::map<int, std::map<std::string, particle_template*>>* clust, 
    std::map<int, std::map<int, float>>* bin_data, 
    float alpha = 0.85, long max_iter = 1e6, 
    float norm_lim = 1e-6, int nprt = 2
); 

#endif
