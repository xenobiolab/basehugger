"""
sb_hyperparams.py

Settings for sb_train.py and sb_infer.py (CTC models).
Override any value per run with --params '{...}' or --params-override config.json.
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
### Input Datasets  ################################################################################################
####################################################################################################################

# Training data: .npz file(s) or folder(s) of .npz files. Replace with your own paths.
training_chunks = ['/path/to/xna_chunks', '/path/to/dna_chunks']

# Optional held-out chunk files evaluated during training
external_validation_chunks = []

# Chunk files for running sb_infer.py directly (basehugger.py inference passes -c instead)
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
max_label0_chunks = 20000000  # e.g. 2000000

# Maximum total label-1 (XNA / modified) chunks to use across all input files.
# Set to None to use all available label-1 chunks. (Default = None)
max_label1_chunks = 5000000 # e.g. 500000

# Seed for subsampling RNG. If None, falls back to torch_seed.
# Fixing this makes the sampled subset reproducible across runs. (Default = None)
subsample_seed = None

####################################################################################################################
### Training setup #################################################################################################
####################################################################################################################


### Training Directories
#Generate a folder (relative) where training is logged. (example: 'results')
output_working_directory = os.path.join(_bh_root, 'results')

# If True, write experiment_tracking/ under each run (config.json, metrics.jsonl, environment.json)
experiment_tracking_enabled = True

# PyTorch model architecture
model_file = os.path.join(_bh_root, 'models', 'CTC_LSTM.py')

#Save final pytorch model to results direectory. Set to false to conserve on data generation.(Default = True)
model_save_final_checkpoint = True

# Save a model checkpoint every N epochs (0 disables periodic saving)
model_checkpoint_save_interval = 5

#Load model from a previous checkpoint path OR provide a checkpoint directory found in {output_working_directory} (Default = None) (e.g.None,  'd80e-284a-83d9-3b10'; '/home/user/path/basehugger/results/d80e-284a-83d9-3b10')
model_checkpoint = None #'bbaa-0cc8-7481-c024' # (Default: None)

#Requires a model_checkpoint_path. If True, resets the optimizer for fine tuning. If False, resumes model from prior checkpoint initialized using prior optimizer. (Defualt = True).
model_checkpoint_finetune = True

#Freezing strategy for fine tuning. Can be:
model_freeze_layers = 's_optimization'

#Print trainable and frozen layers to console. (Default = False)
model_freeze_layers_verbose  = True

### Inference directories 
#Default model for inference when -m is not given
inference_model = os.path.join(_bh_root, 'bh_models', 'LSTM-CTC', 'B_LSTM-CTC_25M', 'best_model_checkpoint.pth')

# CTC Decode training speed up 
model_ctc_decode_train_every = 5

#Checkpoint type to use for inference: "best" (best_model_checkpoint.pth) or "final" (model_checkpoint.pth)
inference_checkpoint = "best"  # Options: "best", "final", or "current"

####Kmer table path 
kmer_table_path = os.path.join(_bh_root, 'kmers', '9mer_10.4.1.csv')



####################################################################################################################
### Data preparation ###############################################################################################
####################################################################################################################

#Validation fraction to use from training chunks
validation_split_ratio = 0.2

#Torch seed
torch_seed = random.randint(1,1000000000)

#Model classification type: binary (1,0) or base (0,1,2,3,4)
classification_type = 'base'

# Number of epochs to train. (Default = 50)
num_epochs = 25 #40

#Generate a pre training report (Default = False).
gen_pretraining_report = False

#If true, masks kmer encoding for focus base. This prevents model from cheating using the raw basecall for standard bases (Default = False), model generalizes worse hen set to True
model_mask_focus_base = True

#Filtered fraction calculations - Filter out lowest confidence {filt_frac} of reads to calculate filtered metrics (default = 0.1). Reported for each epoch but does not affect training. 
model_filt_frac = 0.1

#High confidence filter threshold to use in output report and output confusion matrix. Filters out all chunks of confidence less than inference_high_conf_filter_threshold.  Only affects final output reports. (default = 0.8).
inference_high_conf_filter_threshold = 0.9



####################################################################################################################
### Architecture ###################################################################################################
####################################################################################################################

#Automatically compute class weights based on label distrbtuions  Warning - slow. (Default = False) 
auto_compute_weights = False

#Weights of model classes for A, C, G, T, X training (Default: [1.0, 1.0, 1.0, 1.0, 1.0]). If auto_compute_weights == True, will do element-wise multiplication to auto computed weights. 
model_class_weights_base =[1.0, 1.0, 1.0, 1.0, 1.0] # 

#Weights of model classes for A, T, G, C, X training (Default: [1.0, 1.0])
model_class_weights_binary= [1.0, 1.0]

 # Number of channels in convolutional layers. More channels can capture more features but increase computation time. Convolution layer size increases by 4x for kmer channels. In prior versions, defualt was = 4. Appears that 16 performs slightly better (Default = 16)
model_conv_channels = 128 #32 #16 - 32

 # Number of LSTM layers per LSTM model (forward and reverse) - More layers can capture complex patterns but increase training time. Remora uses a single lstm layer in each direction. (Default = 1) 
model_lstm_layers = 3

 # Number of hidden units in LSTM layers. More units can capture more temporal dependencies but increase training time. This is the LSTM dimension (Default = 64) 
model_lstm_size = 128 #64

 # Make forward and reverse LSTMs also be bidirectional. Note - that by default, LSTM uses two layers in a  bidirectional fasion. This bidirectional setting makes each independent LSTM also be bidirectional (Default = False).
model_lstm_bidirectional = True

# Dorado branch (CTC only)
model_dorado_embed_dim = 64 #default: 64

# Dorado branch (CTC only) - Hidden dimension
model_dorado_hidden = 128 #default: 128

# Input vocab - (CTC only) 
model_dorado_vocab_size = 8   # PAD,A,C,G,T,X,N,MASK

# Output vocab - (CTC only) 
model_ctc_vocab_size = 6       # blank + A,C,G,T,X

# ---------------------------------------------------------------------------
# CTC — Dorado sequence corruption (training only unless noted)
# Chunk label: 0 = DNA / unmodified focus, 1 = XNA / modified focus (X in target).
# Non-focus = full-context Dorado positions except the signal-center index.
# Focus = signal-center index only. MASK is drawn first; MUTATE only if not masked.
#
# Curriculum (separate for focus vs non-focus): multiplies the corresponding probs
# by a scale in [0,1] each epoch. delay=0 and ramp=0 => scale 1.0 from epoch 0.
# ---------------------------------------------------------------------------

# --- Non-focus: rates (per draw, per eligible position; focus index excluded) ---
# Legacy: if a per-label value below is None, fall back to these for BOTH labels.
model_ctc_p_substitute = 0
model_ctc_p_mask_extra = 0.04

# Random substitution among A/C/G/T (None -> model_ctc_p_substitute)
model_ctc_nonfocus_mutate_prob_dna = 0
model_ctc_nonfocus_mutate_prob_xna = 0
# Replace with [MASK] token (None -> model_ctc_p_mask_extra)
model_ctc_nonfocus_mask_prob_dna = 0.1
model_ctc_nonfocus_mask_prob_xna = 0.1

# Non-focus curriculum: scales BOTH non-focus mutate and mask rates together
model_ctc_nonfocus_curriculum_delay_epochs = 0 #5
model_ctc_nonfocus_curriculum_ramp_epochs = 0 #20

# --- Focus: rates (center Dorado token only) ---
# Mask center token (None -> legacy *_unmod/*_mod or model_mask_focus_base)
model_ctc_focus_mask_prob_dna = 1.0
model_ctc_focus_mask_prob_xna = 1.0
# Mutate center if not masked (None -> legacy *_unmod/*_mod, else 0)
model_ctc_focus_mutate_prob_dna = 0.0
model_ctc_focus_mutate_prob_xna = 0.0
# DNA chunks (label 0): allow mutating focus to X as well as A/C/G/T
model_ctc_focus_mutate_include_x_on_dna = False

# Focus curriculum: scales BOTH focus mask and focus mutate probs (use 0/0 to keep focus at full configured strength)
model_ctc_focus_curriculum_delay_epochs = 0
model_ctc_focus_curriculum_ramp_epochs = 0

# Deprecated aliases (xu_ctc_dataset_aug.resolve still reads these if *_dna/*_xna unset):
# model_ctc_focus_mask_prob_unmod / model_ctc_focus_mask_prob_mod
# model_ctc_focus_mutate_prob_unmod / model_ctc_focus_mutate_prob_mod
# model_ctc_focus_mutate_include_x_unmod


# MDLM-style non-focus corruption (optional). When False, non-focus mutate/mask use fixed
# rates above (backward compatible). When True, each training sample draws t in [t_min,t_max]
# and effective rates are base_rate * curriculum_scale * t (same t for mutate and mask).
# Interpret base *_mutate_prob_* / *_mask_prob_* as CEILINGS when MDLM is enabled.
model_ctc_nonfocus_mdlm_variable_t = False
model_ctc_nonfocus_mdlm_t_distribution = "uniform"  # "uniform" | "beta"
model_ctc_nonfocus_mdlm_beta_a = 1.0
model_ctc_nonfocus_mdlm_beta_b = 1.0
model_ctc_nonfocus_mdlm_t_min = 0.0
model_ctc_nonfocus_mdlm_t_max = 1.0


# Validation / inference: True = mask focus like training; False = show true Dorado at focus
model_ctc_eval_mask_focus = True

# Model CTC lambda (=0 no focus loss, pure CTC - adjust to increase loss for focus term).
model_ctc_focus_loss_lambda = 0.3

# Focal gamma for auxiliary focus loss. 0.0 = standard cross-entropy
model_ctc_focus_focal_gamma = 0

# Zero sequence input to ctc model, collapsing it to signal to sequence (CTC) only
model_ctc_zero_seq_input_branch = False

# CTC decode mode for metrics/inference: "greedy" or "beam"
model_ctc_decode_mode = "greedy"

# Beam width when decode_mode == "beam"
model_ctc_beam_width = 8

# Attention heads for dorado calls (default = 4)
model_dorado_attn_heads = 4 #2

# Residual block kernel size (ctc, default = 5)
model_sig_kernel_size = 5 #3

# Reisdual block number (ctc, default = 4)
model_sig_res_blocks = 4





####################################################################################################################
### Learning #######################################################################################################
####################################################################################################################

# Gradient clipping to avoid exploding gradients. Remora uses this, and I cant say how useful it is. (Default = False)
model_enable_grad_clipping = True

# Requires grad clipping to be true. Part of avoiding exploding gradients in model building. (Default = True)
model_enable_rolling_mads = True

 # Dropout rate for regularization. Higher dropout can prevent overfitting but may slow convergence. Remora 2.0 has a bug where this is not used. (Default = 0.3)
model_dropout = 0.3 #0.3 #0.4

#  The number of samples processed before the model's internal parameters are updated. Smaller batch sizes might help escape local valleys in optimization, but be less stable. (Default = 512 ). 
batch_size = 512 #512 

# Number of epochs to linearly ramp up the learning rate to stabilize early training. default = 0
learning_warmup_epochs = 2

#Learning rate for model. (Default = 0.001)
learning_rate = 0.0002 #2e-4
#learning_rate = 0.001

#Enable learning rate scheduler. Set point using learning_rate_eta_min variable. If disabled, learning rate is fixed throughout all epochs. (Default = True). 
learning_rate_scheduler_enabled = True

#learning_rate scheduler. Default matches Remora's DEFAULT_SCH_VALUES. Learning rate will decrease to this set point over the course of n_epochs. (Default = 1e-6)
learning_rate_eta_min= 1e-5

#Weight decay parameter (Default = 1e-4 )
learning_weight_decay = 1e-4 #1e-4

# Use high confidence filter to focus learning on lower confidence reads (Default = false)
learning_high_confidence_filter = False

# Use adaptive loss weighting based on per-class performance gaps (Default = False).When enabled, automatically adjusts class weights to prevent overfitting/underfitting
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

# ===== LEARNING WEIGHTS =====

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
augmentation_noise_level = 0.04 #0.04 #0.03

# Data augmention - sequence masking can be used to lower importance of encoded kmer sequence features during training. No mask =  1; Mask out all sequence  = 0. (Default = 1)
augmention_mask_sequence_features = 1

#Prefetch factor and number of workers
device_prefetch_factor = 8

#Number of cpu workers to use 
device_num_workers = 8



####################################################################################################################
### Chunk preparation parameters ###################################################################################
####################################################################################################################

#Extent of chunk context (centered around modified base) 
chunk_context = '50 50'

# Kmer context 
kmer_context = '4 4'

# Basecall anchor 
bc_anchor = True

# XNA base pairs for reverse complement mapping
xna_base_pairs = ['BS','PZ','DX']

# Default strand orientation ('+' or '-')
default_strand = '+'



# Training Parity Features
training_batch_log = True
training_shuffle = True
