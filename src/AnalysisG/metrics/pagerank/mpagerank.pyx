# cython: language = c++
# cython: language_level = 3

from libcpp               cimport bool
from libcpp.map           cimport map
from libcpp.string        cimport string
from libcpp.vector        cimport vector
from cython.parallel      cimport prange
from AnalysisG.core.tools cimport tools, enc, env, enc_list

cdef class PageRankMetric(MetricTemplate):

    def __cinit__(self):

        self.mtp    = new pagerank_metric()
        self.fth    = new fetching()
        self.params = &self.fth.params

        self.mtx = <metric_template*>(self.mtp)

        self.root_leaves = {}
        self.root_fx     = {}
        self.plots       = {}

        self.targets     = {}
        self.output      = ""
        self.cache       = ""
        self.weights     = ""
        self.threads     = 12

        self.default_plt = None

    def __dealloc__(self):

        self.mtx = NULL;
        del self.mtp
        del self.fth

    def generate_read(self, list modes, fx):
        cdef pagerank_metric* mtr = self.mtp
        cdef fetching*        ftc = self.fth
        for i in modes: fx(self, i)

        cdef vector[string] plts = enc_list(list(self.plots))
        cdef vector[string] mlts = enc_list(list({i : True for i in modes}))

        ftc.set_figures(&plts)
        ftc.set_modes(&mlts)
        ftc.params.output = enc(self.output + ("" if self.output[-1] == "/" else "/"))
        for i in self.targets: ftc.set_model(enc(i), enc_list(self.targets[i]))
        ftc.organize()

        cdef string mode_key
        cdef vector[string] raw_lf
        cdef map[string, vector[string]] tree
        cdef map[string, vector[string]] leaves
        for i in self.root_leaves:
            leaves[enc(i.split("_")[-1])] = enc_list(self.root_leaves[i])
            tree[enc(i.split("_")[-1])].push_back(enc(i))

        cdef int kx
        cdef vector[double] prgx
        cdef group_k* lxk = &self.params.grps
        for kx in range(lxk.dset.size()): prgx.push_back(lxk.dset.size())
        for kx in range(lxk.dset.size()): prgx[kx] = 1.0 / prgx[kx]
        for kx in range(lxk.dset.size()): prgx[kx] += prgx[kx] * kx

        cdef string train_kx = b"training"
        cdef string valid_kx = b"validation"
        cdef string eval_kx  = b"evaluation"

        for kx in range(lxk.dset.size()):#, nogil = True, num_threads = 10):
            if not lxk.dset[kx].is_file: continue

            fetch_data(lxk.dset[kx].train, tree[train_kx], leaves[train_kx])
            fetch_data(lxk.dset[kx].valid, tree[valid_kx], leaves[valid_kx])
            fetch_data(lxk.dset[kx].eval , tree[eval_kx] , leaves[eval_kx] )
            ftc.reference(&lxk.dset[kx])
