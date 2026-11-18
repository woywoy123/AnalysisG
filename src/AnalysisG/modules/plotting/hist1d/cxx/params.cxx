#include <visual/TH1F.h>
#include <algorithm>
#include <cmath>

bool th1f::verify_params(){
    bool passed = true;
    passed *= this -> verify_binning();
    passed *= this -> verify_normalize();
    passed *= this -> verify_overflow();
    passed *= this -> verify_underflow(); 
    passed *= this -> verify_step(); 
    return (passed) ? true : this -> verify_params();
}

bool th1f::verify_binning(){
    this -> visual -> binning = binning_mode(&this -> Binning);
    if (this -> visual -> binning != binning_enum::invalid){return true;}
    this -> warning("Invalid Binning Algorithm. Reverting to Automatic"); 
    this -> Binning = "automatic";
    return false; 
}


bool th1f::verify_normalize(){
    this -> visual -> normalize = normal_mode(&this -> Density);
    if (this -> visual -> normalize != normal_enum::invalid){return true;}
    this -> warning("Invalid Normalization Algorithm. Reverting to None"); 
    this -> Density = "none"; 
    return false;
}

bool th1f::verify_overflow(){
    this -> visual -> overflow  = flow_mode(&this -> Overflow);
    if (this -> visual -> overflow != flow_enum::invalid){return true;}
    this -> warning("Invalid Overflow Algorithm. Reverting to None"); 
    this -> Overflow = "none"; 
    return false; 

}

bool th1f::verify_underflow(){
    this -> visual -> underflow = flow_mode(&this -> Underflow); 
    if (this -> visual -> underflow != flow_enum::invalid){return true;}
    this -> warning("Invalid Underflow Algorithm. Reverting to None"); 
    this -> Underflow = "none"; 
    return false; 
}

bool th1f::verify_step(){
    if (this -> x_axis -> step != 0){return true;}
    this -> warning("Invalid Bin Width. Ignoring"); 
    this -> x_axis -> step = -1.0; 
    return false; 
}

