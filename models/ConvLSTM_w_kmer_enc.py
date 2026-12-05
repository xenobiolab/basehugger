"""
ConvLSTM_w_kmer_enc.py

Base ConvLSTM model for feature engineering comparison.
This is the baseline model that uses:
- Raw signal only (1 channel)
- Encoded k-mer features

This model serves as the baseline for comparison with ComplexConvLSTM_w_kmer_diff.py,
which uses enhanced features:
- Raw signal + Expected signal + Signal difference (3 channels)
- Encoded k-mer features

The kmer encoding is identical to Transformer_w_kmer_diff.py to ensure consistency
across all models.

Author: J. A. Marchand / Basehugger Team
"""

import torch.nn as nn
import torch
import numpy as np
from torch.utils.data import Dataset

def swish(x):
    return x * torch.sigmoid(x)

class ModelDataset(Dataset):
    """Dataset for base ConvLSTM model - uses raw signal + encoded kmer only"""
    def __init__(self, chunk_file, use_five_class=False, training=False, noise_level=0, mask_focus_base=False):
        if isinstance(chunk_file, str):
            data = np.load(chunk_file)
        else:
            data = chunk_file
        self.sigs = data['sig_tensor']
        self.seqs = data['seq_array']
        self.seq_lens = data['seq_lens']
        self.labels = data['labels']
        self.seq_mappings = data['seq_mappings']
        self.kmer_context_bases = data['kmer_context_bases']
        self.use_five_class = use_five_class
        self.noise_level = noise_level
        self.training = training
        self.mask_focus_base = mask_focus_base
        self.read_ids = data['read_ids']
        self.read_focus_bases = data['read_focus_bases']

    def _apply_noise(self, signal):
        """Apply noise augmentation if in training mode."""
        if self.training and self.noise_level > 0:
            noise = torch.randn_like(signal) * self.noise_level
            return signal + noise
        return signal
   
    def __len__(self):
        return len(self.labels)
    
    def _convert_seq_to_string(self, seq_array):
        """Convert numeric sequence array to string."""
        idx_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
        return ''.join(idx_to_base[x] for x in seq_array if x != -1)

    def __getitem__(self, idx):
        # Signal processing (shape: batch, channels, length)
        sig = torch.from_numpy(self.sigs[idx].copy()).float()  # Should be (100,)
        
        # Reshape to (channels=1, length)
        sig = sig.reshape(1, -1)  # First reshape for single example
        
        # Add noise to signal during training
        sig = self._apply_noise(sig)  # Apply noise augmentation if in training mode
        
        # Get signal length dynamically
        signal_length = sig.shape[1]  # Get length from the signal tensor

        # Get sequence and create one-hot encoding
        seq = torch.from_numpy(self.seqs[idx].copy()).long()  # Shape: (28,)
        seq = torch.clamp(seq, min=0, max=4)  # Now including X (4)
        seq_onehot = torch.nn.functional.one_hot(seq, num_classes=5).permute(1, 0).float()  # Shape: (5, 28)
        
        seq_len = self.seq_lens[idx]

        #Find signal center and determine center base
        signal_center = signal_length//2
        center_pos = np.searchsorted(self.seq_mappings[idx][:seq_len+1], signal_center, side='right')
        center_base = self.seqs[idx][center_pos + self.kmer_context_bases[0] -1]

        ## Re-process labels for multiclassification models
        if self.use_five_class:
            if self.labels[idx] == 1:
                new_label = 4  # X
            else:
                new_label = center_base
            label = torch.tensor(new_label).long()
        else:
            label = torch.tensor(self.labels[idx]).long()

        ## Mask focus position in sequence 
        enc_seqs = self.seqs[idx].copy()  
        if self.mask_focus_base:
            signal_center = signal_length//2
            center_pos = np.searchsorted(self.seq_mappings[idx][:seq_len + 1], signal_center, side='right')
            enc_seqs[center_pos+ self.kmer_context_bases[0] -1] = 4

        ##Calculate encoded kmers (same as Transformer_w_kmer_diff.py)
        # Create encoded kmers with fixed size
        before_context, after_context = self.kmer_context_bases
        kmer_len = before_context + after_context + 1
        enc_kmer_len = 4 * kmer_len

        # Pre-allocate the tensor for kmer encoding
        enc_kmer = np.zeros((enc_kmer_len, signal_length), dtype=np.float32)

        # Get sequence data
        seq = self.seqs[idx]  # Get full sequence for k-mer context
        mappings = self.seq_mappings[idx]
        
        # Process each k-mer position - Fast mode (same as Transformer_w_kmer_diff.py)
        for kmer_pos in range(kmer_len):
            enc_offset = 4 * kmer_pos
            
            # Get valid sequence positions for this k-mer position
            valid_seq_pos = np.arange(seq_len)
            valid_mask = valid_seq_pos + kmer_pos < len(seq)
            valid_seq_pos = valid_seq_pos[valid_mask]
            
            if len(valid_seq_pos) == 0:
                continue
            
            # Get bases and their mappings
            bases = enc_seqs[valid_seq_pos + kmer_pos]
            starts = mappings[valid_seq_pos]
            ends = mappings[valid_seq_pos + 1]

            # Set values for valid positions
            for i, (base, start, end) in enumerate(zip(bases, starts, ends)):
                if base != -1 and base != 4 and start < end:
                    enc_kmer[enc_offset + base, start:end] = 1.0

        ##Generate tensors
        enc_kmer = torch.from_numpy(enc_kmer)
        seq_mapping = torch.from_numpy((self.seq_mappings[idx][:29]).copy()).long()  # Prev [:29] 28 + 1 for the end position
        seq_len = torch.tensor(self.seq_lens[idx]).long()

        return {
            'signal': sig,             # Shape: (1, 100) - RAW SIGNAL ONLY
            'sequence': seq_onehot,    # Shape: (5, 28)
            'enc_kmers': enc_kmer,     # Shape: (36, 100) - ENCODED KMER
            'seq_mapping': seq_mapping,# Shape: (29,)
            'seq_len': seq_len,       # Shape: ()
            'label': label,           # Shape: ()
            'read_id': self.read_ids[idx],  # Read ids
            'read_focus_base': self.read_focus_bases[idx],  # Focus base position
            'basecalled_center_base': center_base, #Label of the center base from raw basecall
            'read_center_base': center_base  # identity of focus base
        }

class ModelClass(nn.Module):
    """Base ConvLSTM model - uses raw signal + encoded kmer only"""
    def __init__(self, config):
        super().__init__()
        # Extract parameters from config with defaults
        self.num_classes = config.get('num_classes', 2)
        self.sequence_mask = config.get('sequence_mask', 1) #Full sequence masking (1 = no mask, 0 = full mask)
        kmer_len = config.get('kmer_len', 9) 
        conv_channels = config.get('conv_channels', 16)
        lstm_dim = config.get('lstm_dim', 64)
        num_lstm_layers = config.get('lstm_num_layers', 1)
        bidirectional = config.get('lstm_bidirectional', False)
        fc_hidden = config.get('fc_hidden', 64)
        dropout = config.get('dropout', 0.3) #Dropout fraction of neurons 
        debug_verbose = config.get('debug_verbose', False) #Debug options 
        num_classes = self.num_classes
        size = lstm_dim 

        # Signal pathway - ONLY RAW SIGNAL (1 channel)
        self.sig_conv1 = nn.Conv1d(1, conv_channels, 5)  # Input: 1 channel (raw signal only)
        self.sig_bn1 = nn.BatchNorm1d(conv_channels)
        self.sig_conv2 = nn.Conv1d(conv_channels, conv_channels*4, 5)
        self.sig_bn2 = nn.BatchNorm1d(conv_channels*4)
        self.sig_conv3 = nn.Conv1d(conv_channels*4, size, 9, 3)
        self.sig_bn3 = nn.BatchNorm1d(size)

        # K-mer pathway - encoded kmer
        self.seq_conv1 = nn.Conv1d(kmer_len * 4, conv_channels*4, 5)
        self.seq_bn1 = nn.BatchNorm1d(conv_channels*4)
        self.seq_conv2 = nn.Conv1d(conv_channels*4, size, 13, 3)
        self.seq_bn2 = nn.BatchNorm1d(size)

        # Merge pathway
        self.merge_conv1 = nn.Conv1d(size * 2, size, 5)
        self.merge_bn = nn.BatchNorm1d(size)
        
        # LSTM layers
        self.lstm1 = nn.LSTM(size, size, num_lstm_layers, bidirectional=bidirectional)
        self.lstm2 = nn.LSTM(size * 2 if bidirectional else size, 
                            size, 
                            num_lstm_layers, 
                            bidirectional=bidirectional)
        
        # Dynamically choose FC architecture based on fc_hidden
        final_size = size * 2 if bidirectional else size

        if fc_hidden <= size:
            # Single layer if fc_hidden matches LSTM size
            self.fc = nn.Linear(final_size, num_classes)
        else:
            # Two layers if fc_hidden is different
            self.fc1 = nn.Linear(final_size, fc_hidden)
            self.fc2 = nn.Linear(fc_hidden, num_classes)
        
        self.dropout = nn.Dropout(p=dropout)
        self.debug_verbose = debug_verbose

    def forward(self, batch):
        # Extract inputs from batch
        signal = batch['signal']  # Raw signal only: (batch, 1, length)
        enc_kmers = batch['enc_kmers']  # Encoded kmers: (batch, kmer_len*4, length)
        
        # Signal pathway - raw signal only
        sigs_x = swish(self.sig_bn1(self.sig_conv1(signal)))
        sigs_x = swish(self.sig_bn2(self.sig_conv2(sigs_x)))
        sigs_x = swish(self.sig_bn3(self.sig_conv3(sigs_x)))
        
        # Sequence pathway - encoded kmer
        seqs_x = swish(self.seq_bn1(self.seq_conv1(enc_kmers)))
        seqs_x = swish(self.seq_bn2(self.seq_conv2(seqs_x)))

        # Sequence masking (optional step for model testing)
        seqs_x = seqs_x * self.sequence_mask  # This will force the model to use signal information

        # Merge pathways
        z = torch.cat((sigs_x, seqs_x), 1)
        z = swish(self.merge_bn(self.merge_conv1(z)))
        
        # LSTM processing
        z = z.permute(2, 0, 1)  # (time, batch, features)
        z = swish(self.lstm1(z)[0])

        # Flips the sequence, processes it backwards
        z = torch.flip(swish(self.lstm2(torch.flip(z, (0,)))[0]), (0,))
        z = z[-1].permute(0,1)  # Take last timestep
        
        # Classification
        z = self.dropout(z)

        # Dynamically choose close based on fc layer
        if hasattr(self, 'fc'):
            # Single layer path
            z = self.fc(z)
        else:
            # Two layer path
            z = swish(self.fc1(z))
            z = self.dropout(z)
            z = self.fc2(z)
        
        return z

    def predict(self, batch):
        """Make predictions with probability scores.
        
        Args:
            batch (dict): Dictionary containing model inputs including:
                - signal: Raw signal tensor
                - enc_kmers: Encoded k-mers tensor
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(batch)
            probabilities = torch.softmax(outputs, dim=1) 
            predictions = torch.argmax(probabilities, dim=1)
        return predictions, probabilities
