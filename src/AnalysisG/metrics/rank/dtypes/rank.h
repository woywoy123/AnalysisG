#ifndef METRIC_DTYPES_RANK_H
#define METRIC_DTYPES_RANK_H

#include <dtypes/enums.h>
#include <vector>

struct prc_t {

    double pt     = 0;
    double eta    = 0; 
    double phi    = 0; 
    double mass   = 0; 
    double energy = 0;

    long  chn     = 0;
    float score   = 0; 
    bool  valid   = false; 

    int n_other   = 0;
    int n_lepton  = 0;
    int n_bquark  = 0;

    channel_e dcy = channel_e::undefined; 
    masking_e tpx = masking_e::none; 
}; 

struct rank_t {

    int npred  = 0;
    int ntruth = 0; 

    std::vector<float> mlp;
    std::vector<prc_t> pr;
    std::vector<prc_t> upr;
    std::vector<prc_t> nom;
    std::vector<prc_t> truth;
    std::vector<prc_t> particles;

    // event meta data
    int  dsid    = 0;
    long idx     = 0; // <-- original index
    process_e prd = process_e::invalid; 
}; 



#endif
