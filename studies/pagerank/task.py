from AnalysisG.models import *

def define_model(mrk, dev):
    gn = Grift()
    gn.name = mrk
    gn.o_edge  = {"top_edge" : "CrossEntropyLoss", "res_edge" : "CrossEntropyLoss"}
    gn.o_graph = {"ntops"    : "CrossEntropyLoss", "signal"   : "CrossEntropyLoss"}
    gn.i_node  = ["pt", "eta", "phi", "energy", "charge"]
    gn.i_graph = ["met", "phi"]
    gn.device = "cuda:" + str(dev)
    return gn

def define_vars(mdl):
    kx   =  ["pt", "eta", "phi", "energy", "is_lep", "is_b", "index"]
    kin  = ["data::node::" + i for i in kx]
    kin += [
            "batch::node::index" , "batch::graph::index",
            "truth::graph::ntops", "truth::edge::top_edge",
            "data::edge::index"  , "data::graph::num_jets", "data::graph::num_leps",
            "prediction::extra::ntops_score", "prediction::extra::top_edge_score",
    ]
    return [mdl.name + "::" + i for i in kin]

def define_read(mtx, mode):
    ev_pn   = ["pt", "eta", "phi", "energy", "chn"]
    ev_ptr  = ["particle_"   + i for i in ev_pn]

    ev_pn   = ["pt", "eta", "phi", "mass", "chn"]
    tps_tru = ["tops_truth_" + i for i in ev_pn]
    tps_npr = ["tops_pr_"    + i for i in ev_pn + ["score"]]
    tps_upr = ["tops_upr_"   + i for i in ev_pn + ["score"]]
    tps_nom = ["tops_nom_"   + i for i in ev_pn + ["score"]]
    evnt_dt = [
       "process_idx", "average_edge", "ntops_scores", "dsid", "ntops_tru", "ntops_prd"
    ]
    mtx.root_leaves["accuracy_" + mode]  = ev_ptr + tps_npr + tps_upr + tps_nom + tps_tru + evnt_dt

