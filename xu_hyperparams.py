"""
xu_hyperparams.py

Description: 
Parameters for xu_train.py and xu_infer.py (LSTM and transformer models).
Will override any value per run with --params '{...}' or --params-override config.json.

By: J. R. Sumabat, G. M. Loia, and J. A. Marchand
Updated: 12/6/2026
"""

import os
import uuid 
import random

# Repo root (the folder containing lib/xu_helper_scripts/). Relative paths below are anchored here so scripts
# work from any folder. Searches upward because a copy of this file is saved in each model's folder.
_bh_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_bh_root, 'lib', 'xu_helper_scripts')) and os.path.dirname(_bh_root) != _bh_root:
    _bh_root = os.path.dirname(_bh_root)
if not os.path.isdir(os.path.join(_bh_root, 'lib', 'xu_helper_scripts')):
    _bh_root = os.getcwd()  # copy saved outside a basehugger checkout: fall back to old behavior


####################################################################################################################

### Training Directories
#Generate a folder (relative) where training is logged. (example: 'results')
output_working_directory = os.path.join(_bh_root, 'results')


####################################################################################################################
### Input Datasets  ################################################################################################
####################################################################################################################

# Training data: .npz file(s) or folder(s) of .npz files. Replace with your own paths.
training_chunks = ['/path/to/xna_chunks', '/path/to/dna_chunks']

# Optional held-out chunk files evaluated during training
external_validation_chunks = []

# Chunk files for running xu_infer.py directly (basehugger.py inference passes -c instead)
inference_chunks = []

####################################################################################################################
### Memory-Efficient Training Parameters  ##########################################################################
####################################################################################################################
# training_chunks can be a single .npz file string, a list of .npz file strings, or a directory path.

# Enable uncompressed disk streaming to prevent out-of-memory errors on massive datasets.
# If True, temporarily uncompresses .npz chunks into memory-mapped .npy files on disk. (Default = False)
memory_efficient_training = True

# Number of chunk files to process simultaneously. Higher numbers improve class 
# mixing/randomization but require more temp disk space if memory_efficient_training is True. (Default = 3)
concurrent_chunk_loading = 26

# Directory where temporary uncompressed .npy files will be stored.
# Ensure this directory has sufficient free space (approx 2x - 3x the size of concurrent uncompressed chunks).
memory_efficient_temp_dir = os.path.join(_bh_root, 'tmp', 'basehugger_mem_cache')

####################################################################################################################
### Chunk Subsampling Parameters  ##################################################################################
####################################################################################################################
# Global caps applied across ALL input files combined. Reads are drawn proportionally
# from each file based on its contribution to the total per-class label count.
# Both parameters are independent: label-0 and label-1 are allocated separately.

# Maximum total label-0 (DNA / unmodified) chunks to use across all input files.
# Set to None to use all available label-0 chunks. (Default = None)
max_label0_chunks = 2000000 # e.g. 2000000

# Maximum total label-1 (XNA / modified) chunks to use across all input files.
# Set to None to use all available label-1 chunks. (Default = None)
max_label1_chunks = 500000  # e.g. 500000

# Seed for subsampling RNG. If None, falls back to torch_seed.
# Fixing this makes the sampled subset reproducible across runs. (Default = None)
subsample_seed = None


# PyTorch model architecture: models/ConvLSTM_w_kmer_enc.py, models/Transformer_w_kmer.py (CTC: sb_hyperparams.py)
model_file = os.path.join(_bh_root, 'models', 'Transformer_w_kmer.py')
#model_file = os.path.join(_bh_root, 'models', 'ConvLSTM_w_kmer_enc.py')

#Save final pytorch model to results direectory. Set to false to conserve on data generation.(Default = True)
model_save_final_checkpoint = True

# Save a model checkpoint every N epochs (0 disables periodic saving)
model_checkpoint_save_interval = 5

#Load model from a previous checkpoint path OR provide a checkpoint directory found in {output_working_directory} (Default = None) (e.g.None,  'd80e-284a-83d9-3b10'; '/home/user/path/basehugger/results/d80e-284a-83d9-3b10')
model_checkpoint = None #'bbaa-0cc8-7481-c024' # (Default: None)

#Requires a model_checkpoint_path. If True, resets the optimizer for fine tuning. If False, resumes model from prior checkpoint initialized using prior optimizer. (Defualt = True).
model_checkpoint_finetune = True

#Freezing strategy for fine tuning. Can be:
# - int: Freeze first N layers (legacy behavior)
# - str: Predefined strategy ('signal_only', 'sequence_only', 'transformer_only', 'classification_only', 'feature_extraction', 's_optimization', 'conservative_s', 'aggressive_s')
# - dict: Custom strategy with specific layer groups
# Recommended for S fine-tuning: 's_optimization' (freezes feature extraction, trains transformer + classification)
model_freeze_layers = 's_optimization'

#Print trainable and frozen layers to console. (Default = False)
model_freeze_layers_verbose  = True


### Inference directories 
#Default model for inference when -m is not given
inference_model = os.path.join(_bh_root, 'bh_models', 'LSTM-FC', 'B_LSTM-FC_25M', 'best_model_checkpoint.pth')

#Checkpoint type to use for inference: "best" (best_model_checkpoint.pth) or "final" (model_checkpoint.pth)
inference_checkpoint = "best"  # Options: "best", "final", or "current"

### Data preparation
#Validation fraction to use from training chunks
validation_split_ratio = 0.2

#Torch seed
torch_seed = random.randint(1,1000000000)

#Model classification type: binary (1,0) or base (0,1,2,3,4)
classification_type = 'base'

# Number of epochs to train. (Default = 50)
num_epochs = 1

#Generate a pre training report (Default = False).
gen_pretraining_report = False

# Enable writing detailed per-batch diagnostics (loss, grad norm, parameter sums) to batch_log.tsv
training_batch_log = True

#If true, masks kmer encoding for focus base. This prevents model from cheating using the raw basecall for standard bases (Default = False), model generalizes worse hen set to True
model_mask_focus_base = True

#Filtered fraction calculations - Filter out lowest confidence {filt_frac} of reads to calculate filtered metrics (default = 0.1). Reported for each epoch but does not affect training. 
model_filt_frac = 0.1

#High confidence filter threshold to use in output report and output confusion matrix. Filters out all chunks of confidence less than inference_high_conf_filter_threshold.  Only affects final output reports. (default = 0.8).
inference_high_conf_filter_threshold = 0.9


### Architrecture 
#Automatically compute class weights based on label distrbtuions  Warning - slow. (Default = False) 
auto_compute_weights = False

#Weights of model classes for A, C, G, T, X training (Default: [1.0, 1.0, 1.0, 1.0, 1.0]). If auto_compute_weights == True, will do element-wise multiplication to auto computed weights. 
#model_class_weights_base =[2.0, 1.0, 1.0, 2.0, 0.25] # [0.9363629579544067, 1.1697039604187012, 1.233697533607483, 1.1415742635726929, 3*1.19787118434906] #
model_class_weights_base =[1.0, 1.0, 1.0, 1.0, 1.0] # [0.9363629579544067, 1.1697039604187012, 1.233697533607483, 1.1415742635726929, 3*1.19787118434906] #

#Weights of model classes for A, T, G, C, X training (Default: [1.0, 1.0])
model_class_weights_binary= [1.0, 1.0]


 # Number of channels in convolutional layers. More channels can capture more features but increase computation time. Convolution layer size increases by 4x for kmer channels. In prior versions, defualt was = 4. Appears that 16 performs slightly better (Default = 16)
model_conv_channels = 128 #16

 # Number of LSTM layers per LSTM model (forward and reverse) - More layers can capture complex patterns but increase training time. Remora uses a single lstm layer in each direction. (Default = 1) 
model_lstm_layers = 1

 # Number of hidden units in LSTM layers. More units can capture more temporal dependencies but increase training time. (Default = 64) 
model_lstm_size = 128

 # Make forward and reverse LSTMs also be bidirectional. Note - that by default, LSTM uses two layers in a  bidirectional fasion. This bidirectional setting makes each independent LSTM also be bidirectional (Default = False).
model_lstm_bidirectional = False

#Number of intermediate channels in attention mechanism for LSTM. Requires _attn model variants. (Default = 32)
model_lstm_attention_channel =  32 

# Kernel size for attention convolutions in attention mechanism for LSTM. Requires _attn model variants. (Default = 5)
model_lstm_attention_kernel_size = 5 

# Number of attention conv layers in attention mechanism for LSTM. Requires _attn model variants. (Default = 2)
model_lstm_attention_layers= 2 

# Number of units in the fully connected layer. More units can improve learning capacity but increase computation. Note must be at least the size of model_lstm_hidden_size. If less than lstm hidden size, this feature will be overwritten.(Default = 64).
model_fc_hidden_size = 128 #64

#number of transformer layers (Default = 2) 
model_transformer_layers = 1

#Number of dimensions for transformer layer hidden size. (Default = 64)
model_transformer_size = 128 #64

#Number of transformer heads. Must be an int that divides transformer hidden size. (Default = 8)
model_transformer_num_heads = 8

#Number of recycles to run in training. Only valid for models with recycle or refinment rounds implemented. 0 = no recycles. (Default = 1)
model_recycle_num = 1


### Learning 
# Gradient clipping to avoid exploding gradients. Remora uses this, and I cant say how useful it is. (Default = False)
model_enable_grad_clipping = True

# Requires grad clipping to be true. Part of avoiding exploding gradients in model building. (Default = True)
model_enable_rolling_mads = True

 # Dropout rate for regularization. Higher dropout can prevent overfitting but may slow convergence. Remora 2.0 has a bug where this is not used. (Default = 0.3)
model_dropout = 0.3 #0.4

#  The number of samples processed before the model's internal parameters are updated. Smaller batch sizes might help escape local valleys in optimization, but be less stable. (Default = 512 ). 
batch_size = 512 #512 

#Learning rate for model. (Default = 0.001)
learning_rate = 0.0005 #2e-4
#learning_rate = 0.001

#Enable learning rate scheduler. Set point using learning_rate_eta_min variable. If disabled, learning rate is fixed throughout all epochs. (Default = True). 
learning_rate_scheduler_enabled = True

#learning_rate scheduler. Default matches Remora's DEFAULT_SCH_VALUES. Learning rate will decrease to this set point over the course of n_epochs. (Default = 1e-6)
learning_rate_eta_min= 1e-4

#Weight decay parameter (Default = 1e-4 )
learning_weight_decay = 1e-4 #1e-4

# Use high confidence filter to focus learning on lower confidence reads (Default = false)
learning_high_confidence_filter = False

# Use adaptive loss weighting based on per-class performance gaps (Default = False)
# When enabled, automatically adjusts class weights to prevent overfitting/underfitting
# Overrides learning_high_confidence_filter when both are enabled
learning_adaptive_loss = False

# Adaptive loss configuration parameters
# Threshold for detecting overfitting (training >> validation accuracy gap)
adaptive_loss_overfitting_threshold = 0.1

# Threshold for detecting underfitting (validation >> training accuracy gap) 
adaptive_loss_underfitting_threshold = -0.05

# Factor to reduce weight when overfitting is detected (Default = 0.7, 30% reduction)
adaptive_loss_weight_reduction_factor = 0.7

# Factor to increase weight when underfitting is detected (Default = 1.2, 20% increase)
adaptive_loss_weight_increase_factor = 1.2

# Loss penalty (multiple) applied to incorrect classifications. Default = 1. Note - requires learning_high_confidence_filter = True (Prior work: set to 2.0) 
learning_weight_misclassification = 3.0 #2.5

# Loss penalty (multiple) applied to low confidence predictions (both correct and incorrect).. Higher values encourage the model to be more confident in its predictions.Default = 1. Note - requires learning_high_confidence_filter = True
learning_weight_low_confidence = 2.0 #2.0   (1.5, 3.0)

# If high_confience_fitler - Maximum fraction of samples to skip. Maximum fraction of samples to skip (Default =  0.1 (conservative), 0.2 (moderate), 0.5 (aggressive)).Only works with high_conf_incorrect. (Default = 0.05). 
learning_filter_max_fraction_skip = 0.08 #0.1

# If high_confience_fitler - Confidence threshold for skipping  (Default = 0.8). In hypertrain, this value incrementally increases each epoch.
learning_filter_confidence_threshold = 0.8  #0.8 (0.95)

# Maximum of learning_filter_confidence_threshold during ramp. Only used by hypertrain. 
learning_filter_max_confidence_threshold = 0.95  #0.95

# Number of epochs of unchanging validation accuracy before adjusting learning rate (Default = 10)
learning_patience = 10

#-Accuracy threshold to track - Breach will lead to early stopping (Default = 0.95)
learning_breach_threshold = 0.95

# Minimum acceptable accuracy for tracking breach - if below this limit, flag will print regarding model instability in training (Default = 0.90)
learning_regression_threshold = 0.90

# Data augmentation standard noise added to signal. Not used by remora. (Default = 0)
augmentation_noise_level = 0.04 #0.03

# Data augmention - sequence masking can be used to lower importance of encoded kmer sequence features during training. No mask =  1; Mask out all sequence  = 0. (Default = 1)
augmention_mask_sequence_features = 1

#Prefetch factor and number of workers
device_prefetch_factor = 8

#Number of cpu workers to use 
device_num_workers = 8


#### Data Preparation Parameters ####

#Extent of chunk context (centered around modified base) 
chunk_context = '50 50'

# Kmer context 
kmer_context = '4 4'

# Basecall anchor 
bc_anchor = True

#### XNA Base Configuration ####
# XNA base pairs for reverse complement mapping
xna_base_pairs = ['BS','PZ','DX']

# Default strand orientation ('+' or '-')
default_strand = '+'

#### Consensus Parameters  ####

# ===== Data Preparation =====

filter_indels = True
filter_focus_indels = False

# ===== PLOTTING PARAMETERS =====

# Name of output plots
OUTPUT_PREFIX = "consensus_basecall"

SHOW_PLOT = False
SAVE_FIGURES = True
# Always include these for comparison
SHOW_ORIGINAL_BASECALLS = True  # Original base predictions
SHOW_NAIVE_MAX_PROB = True      # Simple max probability approach

# ===== GLOBAL SPACING CONSTRAINTS =====
# These constraints are applied to ALL methods
ENFORCE_GLOBAL_CONSTRAINTS = True  # Master switch for global constraints
GLOBAL_X_SPACING = 3        # Minimum distance between X calls (global constraint)
GLOBAL_X_WINDOW = 5         # Max one X per window of this size (global constraint)
# ================================

# ===== FILTER READS BY POSITION CALL ===== 
ENABLE_FILTER_READS_BY_POSITION_CALL = False  # Top level filter for reads based on the raw dorado call at certain positions

# List of (position, call) pairs to filter. Each pair specifies a position and the basecall to filter out (0,1,2,3,4 --> A,C,G,T,X)
FILTER_POSITIONS = [(5, 3), (24,3)]  # Example: filter out reads that have T (3) at position 5

# ===== X CONFIDENCE RATIO ANALYSIS  (Visualized in subplot 3)=====
SHOW_X_CONFIDENCE_RATIO = True   # Toggle to show X confidence ratio plot
MIN_X_CONFIDENCE = 0.7 # Only count "X" if P(X) > MIN_X_CONFIDENCE 
CONFIDENCE_THRESHOLD = 0.90 # Drop all positions where argMax(P(N))<CONFIDENCE_THRESHOLD. Similar to modkit method
ADAPTIVE_THRESHOLD_PERCENTILE = 0.1 #For auto calculated confidence based on top percentile. 


#### Inference Parameters ####
# Path to kmer table for inference (used by models that require kmer tables)
kmer_table_path = os.path.join(_bh_root, 'kmers', '9mer_10.4.1.csv')

# Training Parity Features
training_shuffle = True
