#ifndef METRIC_DTYPES_DENUM_H
#define METRIC_DTYPES_DENUM_H

#include <string>

enum class channel_e {leptonic, hadronic, undefined};
enum class content_e {bquark  , lepton  , other, undefined};
enum class masking_e {masked  , unmasked, nominal, truth, particle, none}; 
enum class figures_e {
    roc_ntop, roc_prc,     truth_mass,
    nominal_score,         nominal_mass,
    pagerank_unmask_score, pagerank_unmask_mass, 
    pagerank_masked_score, pagerank_masked_mass, 
    induced_error,         undefined
};

enum process_t : int {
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
        constexpr process_t tchannel = process_t::t_tchannel;
        constexpr process_t schannel = process_t::t_schannel;
    }
    namespace ttbar {
        constexpr process_t inclusive = process_t::ttbar;
        constexpr process_t ll        = process_t::tt_ll;
        constexpr process_t l         = process_t::tt_l;
    } 
    namespace tttt {
        constexpr process_t SM    = process_t::tttt_SM;
        constexpr process_t m400  = process_t::tttt_m400;
        constexpr process_t m500  = process_t::tttt_m500;
        constexpr process_t m600  = process_t::tttt_m600;
        constexpr process_t m700  = process_t::tttt_m700;
        constexpr process_t m800  = process_t::tttt_m800;
        constexpr process_t m900  = process_t::tttt_m900;
        constexpr process_t m1000 = process_t::tttt_m1000;
    } 
    namespace Z {
        constexpr process_t ll = process_t::Z_ll;
    } 
    namespace W {
        constexpr process_t lv = process_t::W_lv;
    } 

    namespace ZZ {
        constexpr process_t qqll = process_t::ZZ_qqll;
    } 
    
    namespace WZ {
        constexpr process_t qqll = process_t::WZ_qqll;
    } 
    namespace ttZ {
        constexpr process_t qq = process_t::ttZ_qq;
        constexpr process_t vv = process_t::ttZ_vv; 
    }
   
    constexpr process_t tW   = process_t::tW;
    constexpr process_t ttW  = process_t::ttW;
    constexpr process_t ttH  = process_t::ttH;
    constexpr process_t ZH   = process_t::ZH;
    constexpr process_t WH   = process_t::WH;
    constexpr process_t llll = process_t::llll;
    constexpr process_t lllv = process_t::lllv; 
    constexpr process_t llvv = process_t::llvv; 
    constexpr process_t lvvv = process_t::lvvv; 
}

figures_e   figure_mode(std::string* fx); 

process_t   process_sample(std::string* name, int* dsids);
std::string process_group(process_t prc);
std::string decay_mode(channel_e px);
std::string masked_mode(masking_e px); 
std::string cluster_vals(content_e px); 

#endif
