# distutils: language=c++
# cython: language_level=3

from libcpp.string cimport string

cdef extern from "<dtypes/enums.h>" nogil:

    cpdef enum class channel_e:

        leptonic
        hadronic
        undefined

    cpdef enum class content_e:
        bquark
        lepton
        other
        undefined

    cpdef enum class masking_e:

        masked
        unmasked
        nominal
        truth
        particle
        none

    cpdef enum class figures_e:

        roc_ntop
        roc_prc
        truth_mass
        nominal_score
        nominal_mass
        pagerank_unmask_score
        pagerank_unmask_mass
        pagerank_masked_score
        pagerank_masked_mass
        induced_error
        undefined

    cpdef enum class process_e:

        t_tchannel
        t_schannel
        tW
        ttbar
        tt_l
        tt_ll
        ttH
        ttW
        ttZ_qq
        ttZ_vv
        tttt_SM
        tttt_m400
        tttt_m500
        tttt_m600
        tttt_m700
        tttt_m800
        tttt_m900
        tttt_m1000
        Z_ll
        W_lv
        ZZ_qqll
        WZ_qqll
        ZH
        WH
        llll
        lllv
        llvv
        lvvv
        invalid

    cdef figures_e figure_mode(string* fx)

    cdef process_e process_mode(string* name, int* dsid)

    cdef string process_group(process_e prc)

    cdef string masked_mode(masking_e px)

    cdef string decay_mode(channel_e px)

    cdef string cluster_mode(content_e px)



