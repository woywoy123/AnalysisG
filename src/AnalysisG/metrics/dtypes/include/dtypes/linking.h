#ifndef METRIC_DTYPES_LINKING_H
#define METRIC_DTYPES_LINKING_H

#include <structs/switchboards.h>
#include <dtypes/pairing.h>
#include <dtypes/denums.h>
#include <dtypes/base.h>

struct prc_t {
    double pt     = 0;
    double eta    = 0; 
    double phi    = 0; 
    double mass   = 0; 
    double energy = 0;

    long  chn     = 0;
    bool  valid   = false; 
    float score   = 0; 

    int n_other   = 0;
    int n_lepton  = 0;
    int n_bquark  = 0;
    channel_e dcy = channel_e::undefined; 
    masking_e tpx = masking_e::none; 
}; 

struct rank_t {
    int   dsid        = 0;
    int   ntruth      = 0; 
    int   npred       = 0;

    std::vector<float> mlp;
    std::vector<prc_t> pr;
    std::vector<prc_t> upr;
    std::vector<prc_t> nom;
    std::vector<prc_t> truth;
    std::vector<prc_t> particles;
}; 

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

    template <typename T>
    void assign(pairing_r<T>** dx, std::string sx, data_t* dt, pairing_r<T>** dc){
        if (*dx){return;}
        pairing_r<T>* fx = new pairing_r<T>(sx, dt); 
        *dx = fx; *dc = fx; 
    }
    
    template <typename T>
    bool update(std::map<std::string, pairing_r<T>*>* mtx){
        bool out = true;
        typename std::map<std::string, pairing_r<T>*>::iterator itx = mtx -> begin();
        for (; itx != mtx -> end(); ++itx){out *= itx -> second -> fetch();}
        return out; 
    }
}; 

struct linking_t : 
    public tools,
    public notification
{
    
    linking_t();
    ~linking_t();
    void getD(std::map<std::string, data_t*>* rd, long rl); 
    std::map<process_t, std::vector<rank_t*>> raw;

    std::string path; 
    std::string key; 
}; 

#endif
