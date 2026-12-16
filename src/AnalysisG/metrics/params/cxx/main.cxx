#include <dtypes/params.h>
#include <dtypes/rank.h>
#include <tools/tools.h>

fmeta_t::fmeta_t(){

    this -> adj_train = new std::vector<rank_t*>(); 
    this -> adj_valid = new std::vector<rank_t*>(); 
    this -> adj_eval  = new std::vector<rank_t*>(); 

    this -> raw_train = new std::vector<rank_t*>(); 
    this -> raw_valid = new std::vector<rank_t*>(); 
    this -> raw_eval  = new std::vector<rank_t*>(); 
}

void fmeta_t::clear(){
    tools::pflush(&this -> adj_train);
    tools::pflush(&this -> adj_valid);
    tools::pflush(&this -> adj_eval);

    tools::vflush(this -> raw_train);
    tools::vflush(this -> raw_valid);
    tools::vflush(this -> raw_eval );

    tools::pflush(&this -> raw_train);
    tools::pflush(&this -> raw_valid);
    tools::pflush(&this -> raw_eval);
}

fmeta_t::~fmeta_t(){
    tools::pflush(&this -> mrk);
    tools::pflush(&this -> pth);
}

