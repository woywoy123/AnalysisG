#include <dtypes/prank.h>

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


