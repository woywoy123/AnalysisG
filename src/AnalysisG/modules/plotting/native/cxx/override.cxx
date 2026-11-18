#include <visual/base.h>

void visualbase::compile(){}

bool visualbase::verify_params(){return true;}

bool visualbase::init(){
    if (!this -> verify_params()){return false;}
    this -> fig = matplot::figure();
    this -> fig -> backend() -> run_command("unset warnings");
    this -> fig -> ioff();

    this -> fig -> size(
        unsigned(this -> axial[axial_enum::x] -> scaling * 100), 
        unsigned(this -> axial[axial_enum::y] -> scaling * 100)
    );

    return true;
}
