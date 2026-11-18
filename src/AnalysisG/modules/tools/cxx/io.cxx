#include <tools/tools.h>
#include <sys/stat.h>
#include <filesystem>
#include <unistd.h>
#include <cstdlib>

void tools::create_path(std::string input_path){
    tools::replace(&input_path, "./", ""); 
    if (!input_path.size()){return;}
    bool f = tools::is_file(input_path);
    std::vector<std::string> cuts = tools::split(input_path, "/"); 
    
    std::string path = ""; 
    for (unsigned int x(0); x < cuts.size() - f; ++x){
        if (x == cuts.size()-1 && tools::has_string(&cuts[x], ".")){
            continue;
        }
        path += cuts[x] + "/"; 
        mkdir(path.c_str(), S_IRWXU);
    }
}

void tools::rename(std::string start, std::string target){
    std::filesystem::rename(start, target); 
}

void tools::delete_path(std::string input_path){
    struct stat sb;
    if (!stat(input_path.c_str(), &sb)){
        if (S_ISDIR(sb.st_mode)){rmdir(input_path.c_str());}
        else {unlink(input_path.c_str());}
    }
}

bool tools::is_file(std::string path){
    path = tools::absolute_path(path);
    return std::filesystem::is_regular_file(path); 
}

std::vector<std::string> tools::ls(std::string path, std::string ext){
    if (tools::ends_with(&path, "*")){path = tools::split(path, "*")[0];}
    std::vector<std::string> out = {}; 
    std::filesystem::recursive_directory_iterator itr; 
    try {itr = std::filesystem::recursive_directory_iterator(path);}
    catch (...) {return {};}
    for (const std::filesystem::directory_entry& val : itr){
        std::string s = ""; 
        try {s = std::filesystem::canonical(val.path()).string();}
        catch (...){continue;}
        if (!tools::is_file(s)){
            std::vector<std::string> vs = tools::ls(s + "*", ext); 
            for (size_t x(0); x < vs.size(); ++x){
                if (tools::is_file(vs[x])){out.push_back(vs[x]); continue;}
                std::vector<std::string> lx = tools::ls(vs[x] + "*"); 
                tools::unique_key(&lx, &out); 
            }
            continue;
        }
        if (ext.size() && !tools::ends_with(&s, ext)){continue;}
        out.push_back(s); 
    }
    std::vector<std::string> ox = {}; 
    tools::unique_key(&out, &ox); 
    return ox; 
}

std::string tools::absolute_path(std::string path){
    tools::replace(&path, "~", std::string(std::getenv("HOME"))); 
    return std::filesystem::absolute(path).string(); 
}
