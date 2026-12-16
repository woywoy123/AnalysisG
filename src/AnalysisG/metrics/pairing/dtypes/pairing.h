#ifndef METRIC_DTYPES_PAIRING_H
#define METRIC_DTYPES_PAIRING_H

#include <templates/metric_template.h>
struct rank_t; 

template <typename T>
struct pairing_r : public tools {

    pairing_r(std::string nm, std::string mode){
        this -> name   = nm; 
        this -> data_w = new router_t<T>(mode, nm);
        this -> data_r = T(); 
    }
    
    pairing_r(std::string nm, data_t* dt){
        std::string shrt = this -> get_splits(&dt -> leaf_name, ".");
        if (nm == shrt){this -> dtr = dt;}
        this -> name = shrt; 
        this -> data_r = T(); 
    }

    ~pairing_r(){this -> pflush(&this -> data_w);}

    bool fetch(){
        if (!this -> dtr){return false;}
        if (!this -> dtr -> element(&this -> data_r)){
            std::cout << this -> dtr -> leaf_type << std::endl;
            abort();
        }
        return !this -> dtr -> next(); 
    }

    data_t* dtr         = nullptr; 
    router_t<T>* data_w = nullptr;
    std::string name;
    T data_r;
};

std::vector<rank_t*>* getData(std::map<std::string, data_t*>* rd, long* rl);

#endif
