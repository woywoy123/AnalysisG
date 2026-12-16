#ifndef METRIC_DTYPES_PARAMS_H
#define METRIC_DTYPES_PARAMS_H

#include <structs/enums.h>
#include <dtypes/enums.h>
#include <vector>
#include <string>
#include <map>

struct rank_t; 

struct fmeta_t {

    fmeta_t();
    ~fmeta_t();

    void clear();
    
    long index = -1; 
    long epoch = -1;
    long kfold = -1;

    std::string* mrk = nullptr;
    std::string* pth = nullptr; 

    // ------ uncut results -------- //
    std::vector<rank_t*>* raw_train = nullptr; 
    std::vector<rank_t*>* raw_valid = nullptr; 
    std::vector<rank_t*>* raw_eval  = nullptr; 

    // ------ adjusted ------- //
    std::vector<rank_t*>* adj_train = nullptr; 
    std::vector<rank_t*>* adj_valid = nullptr; 
    std::vector<rank_t*>* adj_eval  = nullptr; 
}; 

struct parameters_t {

    std::map<mode_enum, bool> modes;
    std::map<figures_e, bool> figures;

    std::vector<std::string>  models;
    std::vector<std::string>  paths; 

    std::string source = ""; 
    std::string output = "";

    long threads = 0;
    long epochs = -1;
}; 

#endif
