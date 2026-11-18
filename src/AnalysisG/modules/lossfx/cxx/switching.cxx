#include <templates/lossfx.h>
#include <structs/switchboards.h>

loss_enum lossfx::loss_string(std::string name){
    return loss_mode(&name); 
}

opt_enum lossfx::optim_string(std::string name){
    return optim_mode(&name); 
}

scheduler_enum lossfx::scheduler_string(std::string name){
    return sched_mode(&name); 
}

void lossfx::loss_opt_string(std::string vars){
    auto lambb = [this](std::string* v) -> bool   {return this -> has_string(v, "true");};
    auto lambi = [this](std::string* v) -> int    {return std::stoi(*v);}; 
    auto lambd = [this](std::string* v) -> double {return std::stod(*v);}; 
    auto lambv = [this](std::string* v) -> std::vector<double> {
        this -> replace(v, "{", ""); this -> replace(v, "}", ""); 
        std::vector<std::string> vcx = this -> split(*v, ",");
        std::vector<double> vo = {};
        for (size_t x(0); x < vcx.size(); ++x){this -> replace(&vcx[x], " ", "");}
        for (size_t x(0); x < vcx.size(); ++x){vo.push_back(std::stod(vcx[x]));}
        return vo; 
    }; 


    std::string _vars = this -> lower(&vars); 
    std::vector<std::string> vx = this -> split(_vars, "->"); 
    if (vx.size() != 2){
        this -> warning("Invalid parameter: " + vars + "\nExpected Syntax: ::(var -> val | var -> {list})");
        this -> warning("Example: CrossEntropyLoss::(sum -> True | smoothing -> True)");
        return;
    }

    this -> replace(&vx[0], " ", ""); 
    std::string val  = vx[1]; 
    switch (batch_mode(&vx[0])){
        case batch_enum::mean:       this -> lss_cfg.mean       = lambb(&val); return;
        case batch_enum::sum:        this -> lss_cfg.sum        = lambb(&val); return;
        case batch_enum::none:       this -> lss_cfg.sum        = lambb(&val); return;
        case batch_enum::swap:       this -> lss_cfg.swap       = lambb(&val); return;
        case batch_enum::full:       this -> lss_cfg.full       = lambb(&val); return;
        case batch_enum::batch_mean: this -> lss_cfg.batch_mean = lambb(&val); return;
        case batch_enum::target:     this -> lss_cfg.target     = lambb(&val); return; 
        case batch_enum::zero_inf:   this -> lss_cfg.zero_inf   = lambb(&val); return;
        case batch_enum::ignore:     this -> lss_cfg.ignore     = lambi(&val); return;
        case batch_enum::blank:      this -> lss_cfg.blank      = lambi(&val); return;
        case batch_enum::margin:     this -> lss_cfg.margin     = lambd(&val); return; 
        case batch_enum::beta:       this -> lss_cfg.beta       = lambd(&val); return;
        case batch_enum::eps:        this -> lss_cfg.eps        = lambd(&val); return;
        case batch_enum::smoothing:  this -> lss_cfg.smoothing  = lambd(&val); return;
        case batch_enum::weight:     this -> lss_cfg.weight     = lambv(&val); return;
        default: break; 
    }
    this -> warning("Found invalid parameter: " + vars + " skipping"); 
}

