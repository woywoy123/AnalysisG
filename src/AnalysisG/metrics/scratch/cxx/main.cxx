#include <dtypes/scratch.h>
#include <dtypes/rank.h>

scratch_t::scratch_t(){}

scratch_t::~scratch_t(){
    tools::mflush(&this -> dint);
    tools::mflush(&this -> dvint);
    tools::mflush(&this -> dvf);
    tools::mflush(&this -> dvd); 
}

rank_t* scratch_t::build(){
    auto lamb =[this] (
        pairing_r<std::vector<float>>*  score,  pairing_r<std::vector<int>>* chn, 
        pairing_r<std::vector<double>>* mass,   pairing_r<std::vector<double>>* eta,
        pairing_r<std::vector<double>>* phi,    pairing_r<std::vector<double>>* pt, 
        pairing_r<std::vector<double>>* energy
    ) -> std::vector<prc_t> {

        size_t n = 0;
        std::vector<prc_t> out; 
        if      (this -> valid(mass  , &n)){}
        else if (this -> valid(eta   , &n)){}
        else if (this -> valid(chn   , &n)){}
        else if (this -> valid(score , &n)){}
        else {return out;}

        out.resize(n);

        for (size_t x(0); x < n; ++x){
            prc_t* xp = &out[x];
            this -> valid(eta   , &xp -> eta   , x); 
            this -> valid(phi   , &xp -> phi   , x); 
            this -> valid(pt    , &xp -> pt    , x); 
            this -> valid(chn   , &xp -> chn   , x); 
            this -> valid(energy, &xp -> energy, x); 
            this -> valid(mass  , &xp -> mass  , x); 
            this -> valid(score , &xp -> score , x); 
        }
        return out; 
    }; 

    rank_t* rkn = new rank_t();
    if (this -> dsid  ){rkn -> dsid   = this -> dsid   -> data_r;}
    if (this -> ntruth){rkn -> ntruth = this -> ntruth -> data_r;}
    if (this -> npred ){rkn -> npred  = this -> npred  -> data_r;}
    if (this -> mlp   ){rkn -> mlp    = this -> mlp    -> data_r;} 
   
    rkn -> particles = lamb(
        nullptr             , this -> particle_chn, nullptr,
        this -> particle_eta, this -> particle_phi, this -> particle_pt, 
        this -> particle_energy 
    ); 
    
    rkn -> nom = lamb(
        this -> tops_nom_score, this -> tops_nom_chn, this -> tops_nom_mass, 
        this -> tops_nom_eta  , this -> tops_nom_phi, this -> tops_nom_pt, 
        nullptr
    ); 

    rkn -> pr = lamb(
        this -> tops_pr_score, this -> tops_pr_chn, this -> tops_pr_mass, 
        this -> tops_pr_eta  , this -> tops_pr_phi, this -> tops_pr_pt, 
        nullptr
    ); 

    rkn -> upr = lamb(
        this -> tops_upr_score, this -> tops_upr_chn, this -> tops_upr_mass,
        this -> tops_upr_eta  , this -> tops_upr_phi, this -> tops_upr_pt, 
        nullptr
    ); 

    rkn -> truth = lamb(
        nullptr                , this -> tops_truth_chn, this -> tops_truth_mass, 
        this -> tops_truth_eta , this -> tops_truth_phi, this -> tops_truth_pt,
        nullptr
    ); 
    return rkn; 
}






