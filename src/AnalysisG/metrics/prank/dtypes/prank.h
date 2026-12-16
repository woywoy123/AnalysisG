#ifndef METRIC_DTYPES_PRANK_H
#define METRIC_DTYPES_PRANK_H

#include <dtypes/pairing.h>

struct particle_r : public tools {

    ~particle_r(); 
    particle_r(std::string tpy, std::string mode);

    pairing_r<std::vector<double>>* pt     = nullptr;
    pairing_r<std::vector<double>>* eta    = nullptr;
    pairing_r<std::vector<double>>* phi    = nullptr;
    pairing_r<std::vector<double>>* mass   = nullptr;
    pairing_r<std::vector<double>>* energy = nullptr;
    pairing_r<std::vector<float>>*  score  = nullptr;
    pairing_r<std::vector<int>>*    chn    = nullptr;
}; 

#endif

