#ifndef METRIC_DTYPES_PARTICLE_R_H
#define METRIC_DTYPES_PARTICLE_R_H

#include <dtypes/pairing.h>
#include <tools/tools.h>
#include <vector>
#include <map>

struct particle_r : public tools {

    particle_r(std::string tpy, std::string mode);
    ~particle_r(); 

    pairing_r<std::vector<double>>* pt     = nullptr;
    pairing_r<std::vector<double>>* eta    = nullptr;
    pairing_r<std::vector<double>>* phi    = nullptr;
    pairing_r<std::vector<double>>* mass   = nullptr;
    pairing_r<std::vector<double>>* energy = nullptr;
    pairing_r<std::vector<float>>*  score  = nullptr;
    pairing_r<std::vector<int>>*    chn    = nullptr;
}; 


struct misc_r : public tools {
    misc_r(std::string mode);
    ~misc_r(); 

    pairing_r<int>*                dsid         = nullptr;
    pairing_r<int>*                ntops_prd    = nullptr;
    pairing_r<int>*                ntops_tru    = nullptr;
    pairing_r<int>*                process_idx  = nullptr;
    pairing_r<float>*              average_edge = nullptr;
    pairing_r<std::vector<float>>* ntops_scores = nullptr;
};

struct pagerank_t {
    std::string*                      hashing = nullptr; 
    std::vector<particle_template*>*  cluster = nullptr; 
    float                               score = 0; 
}; 


#endif
