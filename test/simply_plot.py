import AnalysisG
import os
from AnalysisG import Analysis
from AnalysisG.core import IO, MetaLookup, Data
from AnalysisG.core.plotting import *
from pathlib import Path

root = str(Path.home() / "Downloads" / "mc16-full") + "/"
# Set to the owner component in the sample directory names before running.
dataset_owner = os.environ["ANALYSISG_DATASET_OWNER"]
sets = [
    root+f"user.{dataset_owner}.342284.Pythia8EvtGen.DAOD_TOPQ1.e4246_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.342284.Pythia8EvtGen.DAOD_TOPQ1.e4246_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.342284.Pythia8EvtGen.DAOD_TOPQ1.e4246_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.342285.Pythia8EvtGen.DAOD_TOPQ1.e4246_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.342285.Pythia8EvtGen.DAOD_TOPQ1.e4246_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.342285.Pythia8EvtGen.DAOD_TOPQ1.e4246_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.346344.PhPy8EG.DAOD_TOPQ1.e7148_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.346344.PhPy8EG.DAOD_TOPQ1.e7148_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.346344.PhPy8EG.DAOD_TOPQ1.e7148_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.346345.PhPy8EG.DAOD_TOPQ1.e7148_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.346345.PhPy8EG.DAOD_TOPQ1.e7148_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.346345.PhPy8EG.DAOD_TOPQ1.e7148_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411073.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411073.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411074.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411074.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411074.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411075.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411075.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411075.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411076.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411076.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411076.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411077.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411077.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411077.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411078.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411078.PhPy8EG.DAOD_TOPQ1.e6798_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411078.PhPy8EG.DAOD_TOPQ1.e6798_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407342.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407342.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407342.PhPy8EG.DAOD_TOPQ1.e6414_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407343.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407343.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407343.PhPy8EG.DAOD_TOPQ1.e6414_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407344.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407344.PhPy8EG.DAOD_TOPQ1.e6414_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407344.PhPy8EG.DAOD_TOPQ1.e6414_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410470.PhPy8EG.DAOD_TOPQ1.e6337_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410470.PhPy8EG.DAOD_TOPQ1.e6337_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410470.PhPy8EG.DAOD_TOPQ1.e6337_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410472.PhPy8EG.DAOD_TOPQ1.e6348_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410472.PhPy8EG.DAOD_TOPQ1.e6348_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410472.PhPy8EG.DAOD_TOPQ1.e6348_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410480.PhPy8EG.DAOD_TOPQ1.e6454_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410480.PhPy8EG.DAOD_TOPQ1.e6454_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410480.PhPy8EG.DAOD_TOPQ1.e6454_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410482.PhPy8EG.DAOD_TOPQ1.e6454_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410482.PhPy8EG.DAOD_TOPQ1.e6454_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410482.PhPy8EG.DAOD_TOPQ1.e6454_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410658.PhPy8EG.DAOD_TOPQ1.e6671_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410658.PhPy8EG.DAOD_TOPQ1.e6671_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410658.PhPy8EG.DAOD_TOPQ1.e6671_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410659.PhPy8EG.DAOD_TOPQ1.e6671_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410659.PhPy8EG.DAOD_TOPQ1.e6671_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410659.PhPy8EG.DAOD_TOPQ1.e6671_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363355.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363355.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363355.Sherpa.DAOD_TOPQ1.e5525_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363356.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363356.Sherpa.DAOD_TOPQ1.e5525_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363356.Sherpa.DAOD_TOPQ1.e5525_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363357.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363357.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363357.Sherpa.DAOD_TOPQ1.e5525_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363358.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363358.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363358.Sherpa.DAOD_TOPQ1.e5525_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363359.Sherpa.DAOD_TOPQ1.e5583_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363359.Sherpa.DAOD_TOPQ1.e5583_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363359.Sherpa.DAOD_TOPQ1.e5583_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363360.Sherpa.DAOD_TOPQ1.e5983_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363360.Sherpa.DAOD_TOPQ1.e5983_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363360.Sherpa.DAOD_TOPQ1.e5983_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.363489.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.363489.Sherpa.DAOD_TOPQ1.e5525_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.363489.Sherpa.DAOD_TOPQ1.e5525_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364100.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364100.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364100.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364101.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364101.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364101.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364102.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364102.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364102.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364103.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364103.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364103.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364104.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364104.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364104.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364105.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364105.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364105.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364106.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364106.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364106.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364107.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364107.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364107.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364108.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364108.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364108.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364109.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364109.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364109.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364110.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364110.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364110.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364111.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364111.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364111.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364112.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364112.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364112.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364113.Sherpa.DAOD_TOPQ1.e5271_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364113.Sherpa.DAOD_TOPQ1.e5271_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364113.Sherpa.DAOD_TOPQ1.e5271_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364114.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364114.Sherpa.DAOD_TOPQ1.e5299_s3126_r10201_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364114.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364115.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364115.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364115.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364116.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364116.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364116.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364117.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364117.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364117.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364118.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364118.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364118.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364119.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364119.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364119.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364120.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364120.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364120.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364121.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364121.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364121.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364122.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364122.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364122.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364123.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364123.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364123.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364124.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364124.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364124.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364125.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364125.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364125.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364126.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364126.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364126.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364127.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364127.Sherpa.DAOD_TOPQ1.e5299_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364127.Sherpa.DAOD_TOPQ1.e5299_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364128.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364128.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364128.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364129.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364129.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364129.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364130.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364130.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364130.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364131.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364131.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364131.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364132.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364132.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364132.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364133.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364133.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364133.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364134.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364134.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364134.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364135.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364135.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364135.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364136.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364136.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364136.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364137.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364137.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364137.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364138.Sherpa.DAOD_TOPQ1.e5313_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364138.Sherpa.DAOD_TOPQ1.e5313_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364138.Sherpa.DAOD_TOPQ1.e5313_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364139.Sherpa.DAOD_TOPQ1.e5313_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364139.Sherpa.DAOD_TOPQ1.e5313_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364139.Sherpa.DAOD_TOPQ1.e5313_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364140.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364140.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364140.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364141.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364141.Sherpa.DAOD_TOPQ1.e5307_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364141.Sherpa.DAOD_TOPQ1.e5307_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364156.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364156.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364156.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364157.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364157.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364157.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364158.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364158.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364158.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364159.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364159.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364159.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364160.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364160.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364160.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364161.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364161.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364161.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364162.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364162.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364162.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364163.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364163.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364163.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364164.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364164.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364164.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364165.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364165.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364165.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364166.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364166.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364166.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364167.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364167.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364167.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364168.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364168.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364168.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364169.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364169.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364169.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364170.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364170.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364170.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364171.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364171.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364171.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364172.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364172.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364172.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364173.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364173.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364173.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364174.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364174.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364174.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364175.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364175.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364175.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364176.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364176.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364176.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364177.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364177.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364177.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364178.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364178.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364178.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364180.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364180.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364180.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364181.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364181.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364181.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364182.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364182.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364182.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364183.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364183.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364183.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364184.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364184.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364184.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364185.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364185.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364185.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364186.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364186.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364186.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364187.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364187.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364187.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364188.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364188.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364188.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364189.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364189.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364189.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364190.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364190.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364190.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364191.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364191.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364191.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364192.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364192.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364192.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364193.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364193.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364193.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364194.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364194.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364194.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r9364_r9315_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364195.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364195.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364195.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364196.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364196.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_s3136_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364196.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364197.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364197.Sherpa.DAOD_TOPQ1.e5340_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364197.Sherpa.DAOD_TOPQ1.e5340_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364250.Sherpa.DAOD_TOPQ1.e5894_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364250.Sherpa.DAOD_TOPQ1.e5894_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364250.Sherpa.DAOD_TOPQ1.e5894_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364253.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364253.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364253.Sherpa.DAOD_TOPQ1.e5916_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364254.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364254.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364254.Sherpa.DAOD_TOPQ1.e5916_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.364255.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10201_r10210_p4512.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.364255.Sherpa.DAOD_TOPQ1.e5916_e5984_s3126_r10724_r10726_p4512.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.364255.Sherpa.DAOD_TOPQ1.e5916_s3126_r9364_p4512.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410464.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410464.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410464.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410465.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410465.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410465.aMcAtNloPy8EvtGen.DAOD_TOPQ1.e6762_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410560.MadGraphPythia8EvtGen.DAOD_TOPQ1.e5803_e5984_s3126_r10201_r10210_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410560.MadGraphPythia8EvtGen.DAOD_TOPQ1.e5803_e5984_s3126_r10724_r10726_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410560.MadGraphPythia8EvtGen.DAOD_TOPQ1.e5803_s3126_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410644.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410644.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410644.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410645.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410645.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410645.PowhegPythia8EvtGen.DAOD_TOPQ1.e6527_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410646.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410646.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410646.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410647.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410647.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410647.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410654.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_r10201_r10210_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410654.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_r9364_r9315_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410654.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_s3136_r10724_r10726_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410655.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_r10201_r10210_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410655.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_r9364_r9315_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410655.PowhegPythia8EvtGen.DAOD_TOPQ1.e6552_e5984_s3126_s3136_r10724_r10726_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410557.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410557.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410557.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410558.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410558.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410558.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6366_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411032.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411032.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411032.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411033.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411033.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411033.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6719_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411036.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411036.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411036.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411037.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411037.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411037.PowhegHerwig7EvtGen.DAOD_TOPQ1.e6702_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411034.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411034.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411034.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411035.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411035.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411035.PhHerwig7EG.DAOD_TOPQ1.e6734_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411082.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411082.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411082.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411085.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411085.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411085.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411086.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.411087.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.411087.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.411087.PhHerwig7EG.DAOD_TOPQ1.e6799_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407348.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407348.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407348.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407349.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407349.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407349.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.407350.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.407350.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.407350.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6884_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410155.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410155.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410156.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410156.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410156.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410157.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410157.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410157.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410218.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410218.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410218.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410219.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410219.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410219.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.410220.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.410220.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.410220.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e5070_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412002.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6817_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412002.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6817_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412002.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6817_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412005.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6867_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412005.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6867_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412005.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e6867_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412043.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e7101_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412043.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e7101_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412043.aMcAtNloPythia8EvtGen.DAOD_TOPQ1.e7101_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412004.aMcAtNloPy8EG.DAOD_TOPQ1.e6888_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412004.aMcAtNloPy8EG.DAOD_TOPQ1.e6888_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412004.aMcAtNloPy8EG.DAOD_TOPQ1.e6888_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412066.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412066.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412066.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412067.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412067.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412067.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412068.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412068.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412068.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412069.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412069.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412069.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412070.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412070.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412070.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+f"user.{dataset_owner}.412071.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10201_p4514.bsm4t_gnn_mc16d_output_root",
    root+f"user.{dataset_owner}.412071.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r10724_p4514.bsm4t_gnn_mc16e_output_root",
    root+f"user.{dataset_owner}.412071.aMcAtNloPy8EG.DAOD_TOPQ1.e7129_a875_r9364_p4514.bsm4t_gnn_mc16a_output_root",
    root+"ttH_tttt_m1000",
#    root+"ttH_tttt_m900",
#    root+"ttH_tttt_m800",
#    root+"ttH_tttt_m700",
#    root+"ttH_tttt_m600",
#    root+"ttH_tttt_m500",
#    root+"ttH_tttt_m400",
]


def mapping(name):
    if "_singletop_"  in name: return "$t$"
    if "_tchan_"      in name: return "$t$"
    if "_Wt_"         in name: return "$Wt$"
    if "_ttbarHT1k_"  in name: return "$t\\bar{t}$"
    if "_ttbar_"      in name: return "$t\\bar{t}$"
    if "_ttbarHT1k5_" in name: return "$t\\bar{t}$"
    if "_ttbarHT6c_"  in name: return "$t\\bar{t}$"
    if "_ttH125_"     in name: return "$t\\bar{t}H$"
    if "_SM4topsNLO"  in name: return "$t\\bar{t}t\\bar{t}$"
    if "_tt_"         in name: return "$t\\bar{t}$"
    if "_ttee."       in name: return "$t\\bar{t}\\ell\\ell$"
    if "_ttmumu."     in name: return "$t\\bar{t}\\ell\\ell$"
    if "_tttautau."   in name: return "$t\\bar{t}\\ell\\ell$"
    if "_ttW."        in name: return "$t\\bar{t}V$"
    if "_ttZnunu."    in name: return "$t\\bar{t}V$"
    if "_ttZqq."      in name: return "$t\\bar{t}V$"
    if "_tW."         in name: return "$tV$"
    if "_tW_"         in name: return "$tV$"
    if "_tZ."         in name: return "$tV$"
    if "_WH125."      in name: return "$VH$"
    if "_WH125_"      in name: return "$VH$"
    if "_ZH125_"      in name: return "$VH$"
    if "_WplvWmqq"    in name: return "$V_{1}V_{2}$"
    if "_WpqqWmlv"    in name: return "$V_{1}V_{2}$"
    if "_WlvZqq"      in name: return "$V_{1}V_{2}$"
    if "_WqqZll"      in name: return "$V_{1}V_{2}$"
    if "_WqqZvv"      in name: return "$V_{1}V_{2}$"
    if "_ZqqZll"      in name: return "$V_{1}V_{2}$"
    if "_ZqqZvv"      in name: return "$V_{1}V_{2}$"
    if "_llll"        in name: return "$\\ell,\\nu$"
    if "_lllv"        in name: return "$\\ell,\\nu$"
    if "_llvv"        in name: return "$\\ell,\\nu$"
    if "_lvvv"        in name: return "$\\ell,\\nu$"
    if "_Wmunu_"      in name: return "$V\\ell\\nu$"
    if "_Wenu_"       in name: return "$V\\ell\\nu$"
    if "_Wtaunu_"     in name: return "$V\\ell\\nu$"
    if "_Zee_"        in name: return "$V\\ell\\ell$"
    if "_Ztautau_"    in name: return "$V\\ell\\ell$"
    if "_Zmumu_"      in name: return "$V\\ell\\ell$"
    if "ttH_tttt"     in name: return "$t\\bar{t}t\\bar{t}H_{" + name.split("tttt_m")[-1].split(".")[0] + "}$"
    print("----> " + name)
    exit()

class MetaX(MetaLookup):

    @property
    def title(self): return mapping(self.meta.DatasetName)

    @property
    def SumOfWeights(self): return self.meta.SumOfWeights[b"sumWeights"]["total_events_weighted"]

    @property
    def GenerateData(self): return DataX(self)

class DataX(Data):

    @property
    def num_events(self): return len(self.data)

    @property
    def sow_weights(self): return sum([self._meta(k).SumOfWeights for k in self._meta.matched])

    def title(self, fname): return self._meta(fname).title

    def hist(self, tlt):
        th = TH1F()
        th.Weights = self.weights
        th.xData   = self.data
        th.Title   = tlt
        return th

def compute_data(io_handle, meta):
    stacks = {}
    for i in io_handle:
        fname = i["filename"].decode("utf-8")
        if fname not in stacks: stacks[fname] = {"w" : [], "v" : []}
        stacks[fname]["v"].append(i[b"nominal.met_met.met_met"]/1000)
        stacks[fname]["w"].append(i[b"nominal.weight_mc.weight_mc"])

    print("finished")
    for fn in stacks:
        data = meta.GenerateData
        data.weights = {fn : stacks[fn]["w"]}
        data.data    = {fn : stacks[fn]["v"]}
        stacks[fn]   = data
    return stacks

def buffs(tl, val, tm):
    if isinstance(val, float): val = round(val, 5)
    l1, v1 = len(tl), str(val)
    return tm + "".join([" "]*(l1 - len(v1))) + v1 + " | "



x = Analysis()
#x.FetchMeta = True
#x.SumOfWeightsTreeName = "sumWeights"
#x.AddSamples(root, "data")
x.Start()
mtx = MetaX(x.GetMetaData)

gxt = []
for i in sets:
    msk = False
    msk += "ttH_tttt" in i
    #msk += "Pythia8EvtGen" in i
    #msk += "PhPy8EG" in i
    #msk += "Sherpa" in i
    #msk += "aMcAtNloPy8EvtGen" in i
    #msk += "MadGraphPythia8EvtGen" in i
    #msk += "PowhegPythia8EvtGen" in i
    #msk += "PowhegHerwig7EvtGen" in i
    #msk += "PhHerwig7EG" in i
    #msk += "aMcAtNloPythia8EvtGen" in i
    msk += "aMcAtNloPy8EG" in i
    if not msk: continue
    gxt.append(i+"/*")

smpl = IO(gxt)
smpl.Verbose = False
smpl.Trees = ["nominal"]
smpl.Leaves = ["weight_mc", "met_met"]
opt = compute_data(smpl, mtx)

prc = {}
for k in opt:
    tlt = opt[k].title(k)
    if tlt not in prc: prc[tlt] = []
    prc[tlt].append(opt[k])

prc = {tlt : sum(prc[tlt]) for tlt in prc}

titles = [
    "Sample Processed           ",
    "Exp. Yield (lumi*x-section)",
    "x-section (fb) ",
    "Num. Events (unweighted)",
    "Sum of Weights (Tree)",
    "Scale factor (Exp. yield / sum of weights)",
    "Yield (Scale factor * histogram)",
    ""
]

h = {}
print(" | ".join(titles))
for prx in prc:
    data = prc[prx]
    hx  = data.hist(prx)

    tmp = ""
    tmp = buffs(titles[0], prx, tmp)
#    tmp = buffs(titles[1], data.expected_events, tmp)
#    tmp = buffs(titles[2], i.cross_section, tmp)
    tmp = buffs(titles[3], data.num_events, tmp)
    tmp = buffs(titles[4], data.sow_weights, tmp)
#    tmp = buffs(titles[5], i.scale_factor, tmp)
    tmp = buffs(titles[6], float(sum(hx.counts)), tmp)
    h[float(sum(hx.counts))] = hx
    print(tmp)

comb = TH1F()
comb.Stacked = True
comb.yScaling = 5*4.8
comb.xScaling = 5*6.4
comb.Histograms = [h[k] for k in sorted(list(h))]
comb.LegendSize = 0.1
comb.Title  = "Weighted Missing Transverse Energy"
comb.xTitle = "Missing ET (GeV)"
comb.yTitle = "Events / (4 GeV)"
comb.xBins = 250
comb.xMin = 0
comb.xMax = 1000
comb.yMin = 0.1
comb.xStep = 100
comb.yLogarithmic = True
comb.Filename = "weighted_hists"
comb.SaveFigure()


