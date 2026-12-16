#ifndef METRIC_DTYPES_DENUM_H
#define METRIC_DTYPES_DENUM_H
#include <string>

enum class channel_e {
    leptonic, hadronic, undefined
};

enum class content_e {
    bquark  , lepton  , other, undefined
};

enum class masking_e {
    masked, unmasked, nominal, truth, particle, none
}; 

enum class figures_e {
    roc_ntop, 
    roc_prc,     
    truth_mass,
    nominal_score,         
    nominal_mass,
    pagerank_unmask_score, 
    pagerank_unmask_mass, 
    pagerank_masked_score, 
    pagerank_masked_mass, 
    induced_error,
    undefined
};

enum process_e : int {
    t_tchannel, 
    t_schannel, 
    tW, 
    ttbar, 
    tt_l, 
    tt_ll, 
    ttH, 
    ttW, 
    ttZ_qq, 
    ttZ_vv,
    tttt_SM, 
    tttt_m400, 
    tttt_m500, 
    tttt_m600, 
    tttt_m700,
    tttt_m800, 
    tttt_m900, 
    tttt_m1000,
    Z_ll, 
    W_lv, 
    ZZ_qqll, 
    WZ_qqll, 
    ZH, 
    WH,
    llll, 
    lllv, 
    llvv, 
    lvvv,
    invalid
};

namespace processtype {
    namespace t {
        constexpr process_e tchannel = process_e::t_tchannel;
        constexpr process_e schannel = process_e::t_schannel;
    }
    namespace ttbar {
        constexpr process_e inclusive = process_e::ttbar;
        constexpr process_e ll        = process_e::tt_ll;
        constexpr process_e l         = process_e::tt_l;
    } 
    namespace tttt {
        constexpr process_e SM    = process_e::tttt_SM;
        constexpr process_e m400  = process_e::tttt_m400;
        constexpr process_e m500  = process_e::tttt_m500;
        constexpr process_e m600  = process_e::tttt_m600;
        constexpr process_e m700  = process_e::tttt_m700;
        constexpr process_e m800  = process_e::tttt_m800;
        constexpr process_e m900  = process_e::tttt_m900;
        constexpr process_e m1000 = process_e::tttt_m1000;
    } 
    namespace Z {
        constexpr process_e ll = process_e::Z_ll;
    } 
    namespace W {
        constexpr process_e lv = process_e::W_lv;
    } 

    namespace ZZ {
        constexpr process_e qqll = process_e::ZZ_qqll;
    } 
    
    namespace WZ {
        constexpr process_e qqll = process_e::WZ_qqll;
    } 
    namespace ttZ {
        constexpr process_e qq = process_e::ttZ_qq;
        constexpr process_e vv = process_e::ttZ_vv; 
    }
   
    constexpr process_e tW   = process_e::tW;
    constexpr process_e ttW  = process_e::ttW;
    constexpr process_e ttH  = process_e::ttH;
    constexpr process_e ZH   = process_e::ZH;
    constexpr process_e WH   = process_e::WH;
    constexpr process_e llll = process_e::llll;
    constexpr process_e lllv = process_e::lllv; 
    constexpr process_e llvv = process_e::llvv; 
    constexpr process_e lvvv = process_e::lvvv; 
}

figures_e  figure_mode(std::string* fx); 

process_e  process_mode(std::string* name, int* dsids);

std::string process_group(process_e prc);

std::string decay_mode(  channel_e px);

std::string masked_mode( masking_e px); 

std::string cluster_mode(content_e px); 

#endif
