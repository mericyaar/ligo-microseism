from pathlib import Path
from scipy.signal import butter

# :::::::::::::: Parameters :::::::::::::::::::
FS = 4.0 #Hz
DURATION = 14400 #seconds
FILTER_ORDER = 2
FILTER_HP_FREQ = 0.015 # Hz freq of Highpass
FILTER_BAND = (0.025, 0.270) #Hz Freq of Bandpass
FREQ_BAND = (0.030, 0.250) # Where the suppression and CRMS are evaluated
TRIM_Seconds = 400 #seconds how much to trim from each ends

#:::::::::: Controls ::::::::::::::::::
Cavity = 'ALL' # Which  cavity to run, DARM, PRCL,... or ALL
Run_Type = 'Sweep' #Blind: choose which folder to be left out and only evaluate that
                    # Sweep: sweeps through all the folders evaluating all of them seperately as blinds.
Training_Type = 'Noisy' # What type of data to train on, Noisy or Quiet

# Whether to bandpass training folders, if it is false then it highpasses
Bandpass_Training = True 
#Whether to bandpass blind folders, if it is false then it highpasses
# !!! Bandpass Blind does not apply to Sweep, it takes Bandpass Training as the only argument
Bandpass_Blind = True
# Run the additional model delay, that estimates singular linear coefficient and time delay between CPS and OPT
Run_Delay = False

# :::::::::::: Blind Indices :::::::::::
# The indicies of the folders that will be used as blind, leave empty list "[]" if unwanted
Noisy_Blind_idx = [2,6]
Quiet_Blind_idx = []
Causality_gap = 1 # how many samples gap should the input and output have (in samples i.e. 1=0.25s for 4 Hz) 

# ----FIR----
Lookback = 66 #seconds The past FIR engine has access to
Alphas = (1e-7, 3e-7, 6e-7, 1e-6, 3e-6, 6e-6, 1e-5) # Ridge strength list that penalizes higher weights in the linear fit

# ----Linearity Metrics----
Lin_NPERSEG = 4096 # Welch segment (samples) for the coherence estimates
Lin_N_Shifts = 5 # how many time shifts to try for the coherence null
Lin_Block_Minutes = 10.0 # block length of the stationarity test
Lin_Max_Lag = 20.0 #seconds range of the Pearson vs Spearman lag scan
Lin_dCor_Samples = 1500 # distance correlation is O(n^2), so it is evaluated on this many random samples
Lin_dCor_Null = 20 # how many circular shifts build the distance correlation null

# :::::::::::::: Converted Parameters :::::::::::::::::::
TRIM = int(TRIM_Seconds*FS)
TAPS = int(Lookback*FS)

# :::::::::::::: Filters ::::::::::::::::
_HP_SOS  = butter(FILTER_ORDER, FILTER_HP_FREQ, btype='highpass', fs=FS, output='sos')
_LOSS_BP_SOS = butter(FILTER_ORDER, list(FILTER_BAND), btype='bandpass', fs=FS, output='sos')

# :::::::::::::: Definitions ::::::::::::::::
# Change base directory according to where you store the code and the folders
Base_Dir = Path('/Users/mericyasar/ligo-microseism')

# :::::::::::: Data Directories :::::::::::
Noisy_Data = ['1424916018',
              '1420675218',
              '1422266402',
              '1417615060',
              '1417838418',
              '1422316818',
              '1424689218',
              '1420416018',
              '1418934929',
              '1420851618',
              '1424736018',
              '1417846196',
              '1420344018',
              '1423267218',
              '1423274418',
             ]

Quiet_Data = [
    '1435708818', '1435795218', '1436227218', '1440460818', '1433462418',
    '1434067218', '1435276818', '1435903098', '1435968018', '1436400018',
    '1437652918', '1434426707', '1434512334', '1434679218', '1434844818'
]