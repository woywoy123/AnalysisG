#ifndef METRIC_DTYPES_MISC_T_H
#define METRIC_DTYPES_MISC_T_H

#include <dtypes/pairing.h>

struct misc_r : public tools {

    ~misc_r(); 
    misc_r(std::string mode);

    pairing_r<int>*                dsid         = nullptr;
    pairing_r<int>*                ntops_prd    = nullptr;
    pairing_r<int>*                ntops_tru    = nullptr;
    pairing_r<int>*                process_idx  = nullptr;
    pairing_r<float>*              average_edge = nullptr;
    pairing_r<std::vector<float>>* ntops_scores = nullptr;
};

#endif

