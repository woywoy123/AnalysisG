# distutils: language=c++
# cython: language_level=3

from AnalysisG.metrics.dtypes.enums cimport *
from libcpp.vector cimport vector
from libcpp        cimport bool

cdef extern from "<dtypes/rank.h>":

    cdef cppclass prc_t:

        double pt
        double eta
        double phi
        double mass
        double energy

        long  chn
        float score
        bool valid

        int n_other
        int n_lepton
        int n_bquark

        channel_e dcy
        masking_e tpx

    cdef cppclass rank_t:

        int idx
        int dsid
        int ntruth
        int npred

        vector[float] mlp
        vector[prc_t] pr
        vector[prc_t] upr
        vector[prc_t] nom
        vector[prc_t] truth
        vector[prc_t] particles

        process_e prd



