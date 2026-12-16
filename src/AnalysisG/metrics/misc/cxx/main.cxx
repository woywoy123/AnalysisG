#include <dtypes/misc.h>

misc_r::misc_r(std::string mode){
    this -> dsid         = new pairing_r< int >(  "dsid"        , mode); 
    this -> ntops_prd    = new pairing_r< int >(  "ntops_prd"   , mode);
    this -> ntops_tru    = new pairing_r< int >(  "ntops_tru"   , mode); 
    this -> process_idx  = new pairing_r< int >(  "process_idx" , mode);
    this -> average_edge = new pairing_r< float >("average_edge", mode);
    this -> ntops_scores = new pairing_r< std::vector<float> >("ntops_scores", mode); 
}

misc_r::~misc_r(){
    this -> pflush(&this -> dsid); 
    this -> pflush(&this -> ntops_prd); 
    this -> pflush(&this -> ntops_tru); 
    this -> pflush(&this -> process_idx); 
    this -> pflush(&this -> average_edge); 
    this -> pflush(&this -> ntops_scores); 
}



