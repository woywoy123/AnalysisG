#ifndef STRUCTS_SWITCH_H
#define STRUCTS_SWITCH_H

#include <structs/enums.h>
#include <string>
#include <map>

loss_enum       loss_mode(std::string* val); 
opt_enum       optim_mode(std::string* val); 
mode_enum      model_mode(std::string* val); 
batch_enum     batch_mode(std::string* val); 
scheduler_enum sched_mode(std::string* val); 

flow_enum         flow_mode(std::string* val); 
color_enum       color_mode(std::string* val); 
normal_enum     normal_mode(std::string* val); 
binning_enum   binning_mode(std::string* val); 

std::string enums_to_string(graph_enum gr); 
std::string enums_to_string(color_enum st);
std::string enums_to_string(axial_enum ax); 
std::string enums_to_string(flow_enum ax); 
std::string enums_to_string(binning_enum bn); 

std::string model_mode(mode_enum st); 
std::map<mode_enum, std::string> model_mode(std::map<std::string, std::string>* val); 

#endif
