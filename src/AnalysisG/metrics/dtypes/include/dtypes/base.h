#ifndef METRIC_DTYPES_BASE_H
#define METRIC_DTYPES_BASE_H

#include <structs/switchboards.h>
#include <dtypes/denums.h>
#include <vector>
#include <map>

struct linking_t; 

struct info_k {
    void clear();
    long index; 

    std::string mrk;
    std::string epoch;
    std::string kfold;

    bool is_file      = false; 

    linking_t*  train = nullptr;
    linking_t*  valid = nullptr;
    linking_t*  eval  = nullptr; 

}; 

struct group_k {
    std::map<std::string, long> index; 
    std::vector<info_k> dset; 
};

struct setup_t {
    int epochs;
    int kfolds;
    int threads;
    std::string output;
   
    std::vector<std::string> mrkn;  
    std::map<mode_enum, bool> modes;
    std::map<figures_e, bool> figures;
    
    group_k grps;   
}; 






















#endif


