"""RSCpp: post-processing of rheology data recorded with the 2D shear cell.

Modules (import them explicitly, e.g. ``from RSCpp import RheoConfig``):
- RheoConfig:    protocol from Config_Rheo.ini, table of executed steps from expLog.txt
- IOfuncs:       reading data files, column selection by header name
- FTrheo:        Fourier analysis of oscillations (moduli, harmonics, time-resolved moduli)
- AnalysisFuncs: batch processing of the steps listed in expLog.txt
- RheoCorr:      force calibration corrections
"""

__version__ = '0.1.0'
