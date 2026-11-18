#include <visual/TH1F.h>
#include <cmath>

th1f::th1f(){
    this -> prefix = "TH1F";
    this -> x_axis = new axial_t(axial_enum::x); 
    this -> axial[axial_enum::x] = this -> x_axis; 
    this -> axial[axial_enum::x] -> scaling = 1.25 * 6.4;

    this -> y_axis = new axial_t(axial_enum::y); 
    this -> axial[axial_enum::y] = this -> y_axis; 
    this -> axial[axial_enum::y] -> scaling = 1.25 * 4.8; 
}

th1f::~th1f(){
    this -> pflush(&this -> x_axis);
    this -> pflush(&this -> y_axis); 
    this -> axial.clear(); 
}

void th1f::compile(){
    if (!this -> init()){return;}

    this -> fig -> font_size(this -> cosmetic -> font_size);
    this -> fax = this -> fig -> current_axes().get(); 
    this -> fax -> hold(true);
    this -> fax -> title(this -> cosmetic -> title);

    this -> __units__(&this -> y_axis -> title, this -> x_axis, 3);  
    this -> __axis__(this -> x_axis);
    this -> __axis__(this -> y_axis);

    this -> __ticks__(this -> x_axis); 
    this -> __category__(this -> x_axis);
}
