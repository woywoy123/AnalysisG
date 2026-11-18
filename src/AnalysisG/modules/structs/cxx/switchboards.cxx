#include <structs/switchboards.h>
#include <structs/enums.h>
#include <iostream>
#include <cstdint>
#include <sstream>
#include <vector>
#include <string>
#include <map>

std::string lower(std::string* in){
    std::string out = *in;
    for (size_t t(0); t < in -> size(); ++t){out[t] = std::tolower(out[t]);}
    return out;
}

loss_enum loss_mode(std::string* val){
    std::string vl = lower(val); 
    if(vl == "l1loss"                       ){return loss_enum::l1;}
    if(vl == "mseloss"                      ){return loss_enum::mse;}
    if(vl == "ctcloss"                      ){return loss_enum::ctc;}
    if(vl == "bceloss"                      ){return loss_enum::bce;}
    if(vl == "nllloss"                      ){return loss_enum::nll;}
    if(vl == "huberloss"                    ){return loss_enum::huber;}
    if(vl == "kldivloss"                    ){return loss_enum::kl_div;}
    if(vl == "smoothl1loss"                 ){return loss_enum::smooth_l1;}
    if(vl == "poissonnllloss"               ){return loss_enum::poisson_nll;}
    if(vl == "softmarginloss"               ){return loss_enum::soft_margin;}
    if(vl == "multimarginloss"              ){return loss_enum::multi_margin;}
    if(vl == "crossentropyloss"             ){return loss_enum::cross_entropy;}
    if(vl == "marginrankingloss"            ){return loss_enum::margin_ranking;}
    if(vl == "tripletmarginloss"            ){return loss_enum::triplet_margin;}
    if(vl == "bcewithlogitsloss"            ){return loss_enum::bce_with_logits;}
    if(vl == "hingeembeddingloss"           ){return loss_enum::hinge_embedding;}
    if(vl == "cosineembeddingloss"          ){return loss_enum::cosine_embedding;}
    if(vl == "multilabelmarginloss"         ){return loss_enum::multi_label_margin;}
    if(vl == "multilabelsoftmarginloss"     ){return loss_enum::multi_label_soft_margin;}
    if(vl == "tripletmarginwithdistanceloss"){return loss_enum::triplet_margin_with_distance;}
    return loss_enum::invalid_loss; 
}

opt_enum optim_mode(std::string* name){
    std::string vl = lower(name);
    if (vl == "adam"   ){return opt_enum::adam;}
    if (vl == "adagrad"){return opt_enum::adagrad;}
    if (vl == "adamw"  ){return opt_enum::adamw;}
    if (vl == "lbfgs"  ){return opt_enum::lbfgs;}
    if (vl == "rmsprop"){return opt_enum::rmsprop;}
    if (vl == "sgd"    ){return opt_enum::sgd;}
    return opt_enum::invalid_optimizer;
}

scheduler_enum sched_mode(std::string* name){
    std::string vl = lower(name);
    if (vl == "steplr"                    ){return scheduler_enum::steplr;}
    if (vl == "lrscheduler"               ){return scheduler_enum::lrscheduler;}
    if (vl == "reducelronplateauscheduler"){return scheduler_enum::reducelronplateauscheduler;}
    return scheduler_enum::invalid_scheduler;
}

batch_enum batch_mode(std::string* name){
    std::string vl = lower(name);
    if (vl == "mean"      ){return batch_enum::mean       ;}
    if (vl == "sum"       ){return batch_enum::sum        ;}
    if (vl == "none"      ){return batch_enum::sum        ;}
    if (vl == "swap"      ){return batch_enum::swap       ;}
    if (vl == "full"      ){return batch_enum::full       ;}
    if (vl == "batch_mean"){return batch_enum::batch_mean ;}
    if (vl == "target"    ){return batch_enum::target     ;} 
    if (vl == "zero_inf"  ){return batch_enum::zero_inf   ;}
    if (vl == "ignore"    ){return batch_enum::ignore     ;}
    if (vl == "blank"     ){return batch_enum::blank      ;}
    if (vl == "margin"    ){return batch_enum::margin     ;} 
    if (vl == "beta"      ){return batch_enum::beta       ;}
    if (vl == "eps"       ){return batch_enum::eps        ;}
    if (vl == "smoothing" ){return batch_enum::smoothing  ;}
    if (vl == "weight"    ){return batch_enum::weight     ;}
    return batch_enum::invalid; 
}

mode_enum model_mode(std::string* val){
    std::string vl = lower(val); 
    if (vl == "training"  ){return mode_enum::training;}
    if (vl == "validation"){return mode_enum::validation;}
    if (vl == "evaluation"){return mode_enum::evaluation;} 
    return mode_enum::invalid; 
}

std::string model_mode(mode_enum st){
    switch (st){
        case mode_enum::training:   return "training";
        case mode_enum::validation: return "validation";
        case mode_enum::evaluation: return "evaluation";
        default: break;
    }
    return ""; 
}

std::map<mode_enum, std::string> model_mode(std::map<std::string, std::string>* val){
    std::map<mode_enum, std::string> out; 
    std::map<std::string, std::string>::iterator it = val -> begin(); 
    for (; it != val -> end(); ++it){
        std::string v = it -> first; 
        mode_enum md = model_mode(&v); 
        out[md] = it -> second;
    }
    return out; 
}

std::string enums_to_string(graph_enum gr){
    switch(gr){
        case graph_enum::truth_graph:  return "truth::graph::"; 
        case graph_enum::truth_node :  return "truth::node::"; 
        case graph_enum::truth_edge :  return "truth::edge::"; 

        case graph_enum::data_graph:   return "data::graph::"; 
        case graph_enum::data_node :   return "data::node::"; 
        case graph_enum::data_edge :   return "data::edge::"; 

        case graph_enum::node_index:   return "data::node::"; 
        case graph_enum::edge_index:   return "data::edge::"; 
        case graph_enum::batch_index:  return "data::node:"; 

        case graph_enum::weight:       return "data::graph::"; 
        case graph_enum::batch_events: return "data::graph::"; 
        case graph_enum::pred_graph:   return "prediction::graph::"; 
        case graph_enum::pred_node :   return "prediction::node::"; 
        case graph_enum::pred_edge :   return "prediction::edge::"; 
        case graph_enum::pred_extra:   return "prediction::extra::"; 
        default: return "undef"; 
    }
}

binning_enum binning_mode(std::string* val){
    std::string vl = lower(val); 
    if (vl == "automatic"){return binning_enum::automatic;}
    if (vl == "scott"    ){return binning_enum::scott;}
    if (vl == "sqrt"     ){return binning_enum::sqrt;} 
    if (vl == "fixed"    ){return binning_enum::fixed;}
    return binning_enum::invalid; 
}

std::string binning_mode(binning_enum bn){
    switch (bn){
        case binning_enum::automatic: return "automatic";
        case binning_enum::scott:     return "scott"    ;
        case binning_enum::sqrt:      return "sqrt"     ;
        case binning_enum::fixed:     return "fixed"    ;
        default:                      return "undef"    ; 
    }
}

normal_enum normal_mode(std::string* val){
    std::string vl = lower(val); 
    if (vl == "count"      ){return normal_enum::count;}
    if (vl == "density"    ){return normal_enum::density;}
    if (vl == "cummulative"){return normal_enum::cummulative;}
    if (vl == "probability"){return normal_enum::probability;}
    if (vl == "pdf"        ){return normal_enum::pdf;}
    if (vl == "cdf"        ){return normal_enum::cdf; }
    if (vl == "none"       ){return normal_enum::none;} 
    return normal_enum::invalid; 
}

color_enum color_mode(std::string* val){
    std::string vl = lower(val); 
    if (vl == "pink"      ){return color_enum::pink      ;} 
    if (vl == "gray"      ){return color_enum::gray      ;}
    if (vl == "aqua"      ){return color_enum::aqua      ;} 
    if (vl == "teal"      ){return color_enum::teal      ;}
    if (vl == "gold"      ){return color_enum::gold      ;} 
    if (vl == "lime"      ){return color_enum::lime      ;} 
    if (vl == "navy"      ){return color_enum::navy      ;} 
    if (vl == "plum"      ){return color_enum::plum      ;} 
    if (vl == "brown"     ){return color_enum::brown     ;} 
    if (vl == "olive"     ){return color_enum::olive     ;}
    if (vl == "ivory"     ){return color_enum::ivory     ;}
    if (vl == "purple"    ){return color_enum::purple    ;} 
    if (vl == "orange"    ){return color_enum::orange    ;} 
    if (vl == "orchid"    ){return color_enum::orchid    ;} 
    if (vl == "sienna"    ){return color_enum::sienna    ;}
    if (vl == "salmon"    ){return color_enum::salmon    ;} 
    if (vl == "indigo"    ){return color_enum::indigo    ;} 
    if (vl == "violet"    ){return color_enum::violet    ;}
    if (vl == "crimson"   ){return color_enum::crimson   ;} 
    if (vl == "darkblue"  ){return color_enum::darkblue  ;}
    if (vl == "chocolate" ){return color_enum::chocolate ;} 
    if (vl == "slategray" ){return color_enum::slategray ;}
    if (vl == "dodgerblue"){return color_enum::dodgerblue;}
    return color_enum::invalid; 
}

std::string enums_to_string(color_enum st){
    switch (st){
        case color_enum::pink      : return "#ffc0cb"; 
        case color_enum::gray      : return "#808080";
        case color_enum::aqua      : return "#00ffff"; 
        case color_enum::teal      : return "#008080";
        case color_enum::gold      : return "#ffd700"; 
        case color_enum::lime      : return "#00ff00"; 
        case color_enum::navy      : return "#000080"; 
        case color_enum::plum      : return "#dda0dd"; 
        case color_enum::brown     : return "#a52a2a"; 
        case color_enum::olive     : return "#808000";
        case color_enum::ivory     : return "#fffff0";
        case color_enum::purple    : return "#800080"; 
        case color_enum::orange    : return "#ffa500"; 
        case color_enum::orchid    : return "#da70d6"; 
        case color_enum::sienna    : return "#a0522d";
        case color_enum::salmon    : return "#fa8072"; 
        case color_enum::indigo    : return "#4b0082"; 
        case color_enum::violet    : return "#ee82ee";
        case color_enum::crimson   : return "#dc143c"; 
        case color_enum::darkblue  : return "#00008b";
        case color_enum::chocolate : return "#d2691e"; 
        case color_enum::slategray : return "#708090";
        case color_enum::dodgerblue: return "#1e90ff";
        default:                     return "undef";
    }
}

std::string enums_to_string(axial_enum ax){
    switch (ax){
        case axial_enum::x: return "x-axis";
        case axial_enum::y: return "y-axis"; 
        case axial_enum::z: return "z-axis"; 
        case axial_enum::t: return "t-axis"; 
        default:            return "undef"; 
    }
}

std::string enums_to_string(flow_enum ax){
    switch (ax){
        case flow_enum::sum:     return "sum";
        case flow_enum::average: return "average"; 
        case flow_enum::none:    return "none"; 
        default:                 return "undef"; 
    }
}

flow_enum flow_mode(std::string* val){
    std::string vl = lower(val); 
    if (vl == "sum"    ){return flow_enum::sum;}
    if (vl == "average"){return flow_enum::average;}
    if (vl == "none"   ){return flow_enum::none;}
    return flow_enum::invalid; 
}




