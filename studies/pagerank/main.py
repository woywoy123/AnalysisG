from AnalysisG.metrics.pagerank.mpagerank import PageRankMetric
from task import *
from pathlib import Path

paralm = 10
epx    = [i+1 for i in range(200)]
kpx    = [i+1 for i in range(10)]
epx    = ["epoch-" + str(i) + "/k-" + str(j) for i in epx for j in kpx]
modes  = ["validation", "training"]


pr = PageRankMetric()
pr.weights = "~/DESY/thesis-data/gnn-model/training/base/GraphDetectorLep/Grift/"
pr.output  = str(Path("/run/media") / Path.home().name / "1.44.1-64570") + "/"
pr.cache   = "./ProjectName/metric/pagerank"
pr.targets = {
    "MRK-1" : epx, "MRK-2" : epx, "MRK-3" : epx, "MRK-4" : epx,
    "MRK-5" : epx, "MRK-6" : epx, "MRK-7" : epx, "MRK-8" : epx
}
pr.threads = 4
pr.plots = {
    "ROC::ntop"              : True,
    "ROC::prc"               : True,
    "Nominal::Score"         : True,
    "Nominal::Mass"          : True,
    "PageRank::Unmask::Score": True,
    "PageRank::Unmask::Mass" : True,
    "PageRank::Masked::Score": True,
    "PageRank::Masked::Mass" : True
}
pr.generate_read(modes, define_read)

#ana = Analysis()
#ana.Threads = 4
#ana.GraphCache      = "~/DESY/thesis-data/gnn-model/data/graphs/trainig/graph_jets_detector_lep"
#ana.TrainingDataset = "~/DESY/thesis-data/gnn-model/data/k-folds/bk.h5"

#ana.Validation = mode == "validation"
#ana.Evaluation = mode == "evaluation"
#ana.Training   = mode == "training"
#for k in pr: ana.AddMetric(k., k)

#ana.BatchSize  = 20
#ana.Start()


