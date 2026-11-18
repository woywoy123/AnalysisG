#include <dtypes/linking.h>
#include <dtypes/base.h>
#include <tools/tools.h>

void info_k::clear(){
    tools::pflush(&this -> train);
    tools::pflush(&this -> valid);
    tools::pflush(&this -> eval);    
}
