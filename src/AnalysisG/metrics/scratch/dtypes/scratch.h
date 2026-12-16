#ifndef METRIC_DTYPES_SCRATCH_H
#define METRIC_DTYPES_SCRATCH_H

#include <dtypes/pairing.h>

struct rank_t;

struct scratch_t {

    scratch_t();
    ~scratch_t(); 
    
    rank_t* build(); 

    pairing_r<int>* dsid                            = nullptr;
    pairing_r<int>* ntruth                          = nullptr;  
    pairing_r<int>* npred                           = nullptr;

    pairing_r<std::vector<float>>*  mlp             = nullptr;
    pairing_r<std::vector<float>>*  tops_nom_score  = nullptr;
    pairing_r<std::vector<float>>*  tops_pr_score   = nullptr;
    pairing_r<std::vector<float>>*  tops_upr_score  = nullptr;

    // particle
    pairing_r<std::vector<int>>*    particle_chn    = nullptr; 
    pairing_r<std::vector<int>>*    tops_nom_chn    = nullptr; 
    pairing_r<std::vector<int>>*    tops_pr_chn     = nullptr; 
    pairing_r<std::vector<int>>*    tops_upr_chn    = nullptr; 
    pairing_r<std::vector<int>>*    tops_truth_chn  = nullptr; 

    pairing_r<std::vector<double>>* particle_energy = nullptr; 
    pairing_r<std::vector<double>>* particle_eta    = nullptr;
    pairing_r<std::vector<double>>* particle_phi    = nullptr;
    pairing_r<std::vector<double>>* particle_pt     = nullptr;

    // tops nominal 
    pairing_r<std::vector<double>>* tops_nom_mass   = nullptr; 
    pairing_r<std::vector<double>>* tops_nom_eta    = nullptr;
    pairing_r<std::vector<double>>* tops_nom_phi    = nullptr;
    pairing_r<std::vector<double>>* tops_nom_pt     = nullptr;

    // tops pagerank
    pairing_r<std::vector<double>>* tops_pr_mass    = nullptr; 
    pairing_r<std::vector<double>>* tops_pr_eta     = nullptr;
    pairing_r<std::vector<double>>* tops_pr_phi     = nullptr;
    pairing_r<std::vector<double>>* tops_pr_pt      = nullptr;

    // tops unmasked pagerank
    pairing_r<std::vector<double>>* tops_upr_mass  = nullptr; 
    pairing_r<std::vector<double>>* tops_upr_eta   = nullptr;
    pairing_r<std::vector<double>>* tops_upr_phi   = nullptr;
    pairing_r<std::vector<double>>* tops_upr_pt    = nullptr;

    // tops truth
    pairing_r<std::vector<double>>* tops_truth_mass = nullptr; 
    pairing_r<std::vector<double>>* tops_truth_eta  = nullptr;
    pairing_r<std::vector<double>>* tops_truth_phi  = nullptr;
    pairing_r<std::vector<double>>* tops_truth_pt   = nullptr;

    std::map<std::string, pairing_r<int>*>                dint;
    std::map<std::string, pairing_r<std::vector<int>>*>  dvint; 
    std::map<std::string, pairing_r<std::vector<float>>*>  dvf;
    std::map<std::string, pairing_r<std::vector<double>>*> dvd;

    template <typename T, typename K>
    bool valid(pairing_r<T>* val, K* ox){
        if (!val){return false;}
        (*ox) = val -> data_r.size(); 
        return true; 
    }

    template <typename T, typename K>
    void valid(pairing_r<T>* val, K* ox, size_t x){
        if (!val){return;}
        if (x >= val -> data_r.size()){return;}
        (*ox) = val -> data_r[x]; 
    }

    template <typename T>
    void assign(pairing_r<T>** dx, std::string sx, data_t* dt, pairing_r<T>** dc){
        if (*dx){return;}
        pairing_r<T>* fx = new pairing_r<T>(sx, dt); 
        *dx = fx; *dc = fx; 
    }
    
    template <typename T>
    bool update(std::map<std::string, pairing_r<T>*>* mtx){
        bool out = true;
        typename std::map<std::string, pairing_r<T>*>::iterator itx;
        for (itx = mtx -> begin(); itx != mtx -> end(); ++itx){
            out *= itx -> second -> fetch();
        }
        return out; 
    }
}; 




#endif
