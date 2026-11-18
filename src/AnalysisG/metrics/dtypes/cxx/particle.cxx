#include <dtypes/particle.h>

particle_r::particle_r(std::string tpy, std::string mode){
    this -> pt     = new pairing_r<std::vector<double>>(tpy + "_pt"    , mode); 
    this -> eta    = new pairing_r<std::vector<double>>(tpy + "_eta"   , mode);
    this -> phi    = new pairing_r<std::vector<double>>(tpy + "_phi"   , mode); 
    this -> mass   = new pairing_r<std::vector<double>>(tpy + "_mass"  , mode);
    this -> energy = new pairing_r<std::vector<double>>(tpy + "_energy", mode); 
    this -> score  = new pairing_r<std::vector<float>>( tpy + "_score" , mode); 
    this -> chn    = new pairing_r<std::vector<int>>(   tpy + "_chn"   , mode);
}

particle_r::~particle_r(){
    this -> pflush(&this -> pt);
    this -> pflush(&this -> eta); 
    this -> pflush(&this -> phi); 
    this -> pflush(&this -> mass); 
    this -> pflush(&this -> chn);    
    this -> pflush(&this -> energy); 
    this -> pflush(&this -> score); 
}


misc_r::misc_r(std::string mode){
    this -> dsid         = new pairing_r< int >("dsid"        , mode); 
    this -> ntops_prd    = new pairing_r< int >("ntops_prd"   , mode);
    this -> ntops_tru    = new pairing_r< int >("ntops_tru"   , mode); 
    this -> process_idx  = new pairing_r< int >("process_idx" , mode);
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




