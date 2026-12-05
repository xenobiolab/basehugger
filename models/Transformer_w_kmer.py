import torch.nn as nn
import torch
import numpy as np
from torch.utils.data import Dataset
import math 

def swish(x):
    return x * torch.sigmoid(x)

class ModelDataset(Dataset):
    def __init__(self, chunk_data, use_five_class=False,  training=False, noise_level = 0, mask_focus_base = False):
        if isinstance(chunk_data, str):
            data = np.load(chunk_data)
        else:
            data = chunk_data
            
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
        

        ## Re-process labels for multiclassification models
        seq_len = self.seq_lens[idx]
        signal_center = signal_length//2
        center_pos = np.searchsorted(self.seq_mappings[idx][:seq_len+1], signal_center, side='right')
        center_base = self.seqs[idx][center_pos + self.kmer_context_bases[0] -1]

            
        if self.use_five_class:

            #print(f'{self.seqs[idx]} and {center_pos} and cb = {center_base} and {self.seq_mappings[idx]}')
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



        ##Calculate encoded kmers (rate limiting)
        # Create encoded kmers with fixed size
        before_context, after_context = self.kmer_context_bases
        kmer_len = before_context + after_context + 1
        enc_kmer_len = 4* kmer_len

        # Pre-allocate the tensor for kmer encoding
        enc_kmer = np.zeros((enc_kmer_len, signal_length), dtype=np.float32)

        # Get sequence data
        seq = self.seqs[idx]  # Get full sequence for k-mer context
        mappings = self.seq_mappings[idx]
        
        # Process each k-mer position - Fast mode 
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
        #####


        ##Generate tensors
        enc_kmer = torch.from_numpy(enc_kmer)
        seq_mapping = torch.from_numpy((self.seq_mappings[idx][:29]).copy()).long()  # Prev [:29] 28 + 1 for the end position
        seq_len = torch.tensor(self.seq_lens[idx]).long()


        return {
            'signal': sig,             # Shape: (1, 100)
            'sequence': seq_onehot,    # Shape: (5, 28)
            'enc_kmers': enc_kmer,     # Shape: (36, 100)
            'seq_mapping': seq_mapping,# Shape: (29,)
            'seq_len': seq_len,       # Shape: ()
            'label': label,           # Shape: ()
            'read_id': self.read_ids[idx],  # Read ids
            'basecalled_center_base': center_base, #Label of the center base from raw basecall
            'read_focus_base': self.read_focus_bases[idx]  # Focus base
        }
    
class SequenceDataset(Dataset):
    def __init__(self, chunk_file, sequence_length=21):
        self.base_dataset = ModelDataset(chunk_file)  # Your existing dataset
        self.sequence_length = sequence_length
        
        # Group chunks by read_id to form sequences
        self.sequences = self._group_chunks_by_read()
        
    def _group_chunks_by_read(self):
        sequences = {}
        for idx in range(len(self.base_dataset)):
            sample = self.base_dataset[idx]
            read_id = sample['read_id']
            if read_id not in sequences:
                sequences[read_id] = []
            sequences[read_id].append(idx)
        return list(sequences.values())
    
    def __getitem__(self, idx):
        sequence_indices = self.sequences[idx]
        chunks = [self.base_dataset[i] for i in sequence_indices]
        
        # Create sequence of chunks with proper padding
        padded_chunks = self._pad_sequence(chunks)
        return {
            'chunks': padded_chunks,
            'labels': torch.tensor([chunk['label'] for chunk in chunks])
        }
    
    def __len__(self):
        return len(self.sequences)
    
class ModelClass(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Extract parameters from config with defaults
        self.num_classes = config.get('num_classes', 2)
        conv_channels = config.get('conv_channels', 16)
        transformer_dim = config.get('transformer_dim', 64)
        fc_hidden = config.get('fc_hidden', 64)
        # xu_train/xu_infer serialize this setting as transformer_num_layers.
        num_transformer_layers = config.get('transformer_num_layers', 1)
        kmer_len = config.get('kmer_len', 9) 
        self.sequence_mask = config.get('sequence_mask', 1) #Full sequence masking (1 = no mask, 0 = full mask)
        dropout = config.get('dropout', 0.3) #Dropout fraction of neurons 
        debug_verbose = config.get('debug_verbose', False) #Debug options 
        num_heads = config.get('transformer_num_heads', 8) #Number of transformer heads
        num_classes = self.num_classes
        size = transformer_dim        #Set main layer size

        # Signal pathway (keeping convolutional layers)
        self.sig_conv1 = nn.Conv1d(1, conv_channels, 5)
        self.sig_bn1 = nn.BatchNorm1d(conv_channels)
        self.sig_conv2 = nn.Conv1d(conv_channels, conv_channels*4, 5)
        self.sig_bn2 = nn.BatchNorm1d(conv_channels*4)
        self.sig_conv3 = nn.Conv1d(conv_channels*4, size, 9, 3)
        self.sig_bn3 = nn.BatchNorm1d(size)

        # K-mer pathway (keeping convolutional layers)
        self.seq_conv1 = nn.Conv1d(kmer_len * 4, conv_channels*4, 5)
        self.seq_bn1 = nn.BatchNorm1d(conv_channels*4)
        self.seq_conv2 = nn.Conv1d(conv_channels*4, size, 13, 3)
        self.seq_bn2 = nn.BatchNorm1d(size)

        # Merge pathway
        self.merge_conv1 = nn.Conv1d(size * 2, size, 5)
        self.merge_bn = nn.BatchNorm1d(size)
        
        # Replace LSTM with Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=size,
            nhead=num_heads,
            dim_feedforward=size * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'  # Using GELU activation which is common in transformers
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(size, dropout)
        
        # Classification head
        if fc_hidden <= size:
            self.fc = nn.Linear(size, num_classes)
        else:
            self.fc1 = nn.Linear(size, fc_hidden)
            self.fc2 = nn.Linear(fc_hidden, num_classes)
        

        # Add layer norms as class attributes
        self.pre_transformer_norm = nn.LayerNorm(size)
        self.post_transformer_norm = nn.LayerNorm(size)

        self.dropout = nn.Dropout(p=dropout)
        self.debug_verbose = debug_verbose


    def forward(self, batch):
        # Calculate difference features
        signal = batch['signal']
        enc_kmers = batch['enc_kmers']

        # Signal pathway
        sigs_x = swish(self.sig_bn1(self.sig_conv1(signal)))
        sigs_x = swish(self.sig_bn2(self.sig_conv2(sigs_x)))
        sigs_x = swish(self.sig_bn3(self.sig_conv3(sigs_x)))
        
        # Sequence pathway
        seqs_x = swish(self.seq_bn1(self.seq_conv1(enc_kmers)))
        seqs_x = swish(self.seq_bn2(self.seq_conv2(seqs_x)))
        
        # Sequence masking
        seqs_x = seqs_x * self.sequence_mask
        
        # Merge pathways
        z = torch.cat((sigs_x, seqs_x), 1)
        z = swish(self.merge_bn(self.merge_conv1(z)))
        
        # Prepare for transformer (B, C, L) -> (B, L, C)
        z = z.permute(0, 2, 1)
        
        # Add positional encoding
        z = self.pos_encoder(z)
        
        # Pre-transformer normalization
        z = self.pre_transformer_norm(z)
        
        # Transformer processing
        z = self.transformer_encoder(z)
        
        # Post-transformer normalization
        z = self.post_transformer_norm(z)

        
        # Global average pooling instead of taking last timestep
        z = z.mean(dim=1)
        
        # Classification
        z = self.dropout(z)
        if hasattr(self, 'fc'):
            z = self.fc(z)
        else:
            z = swish(self.fc1(z))
            z = self.dropout(z)
            z = self.fc2(z)
        
        return z


    def predict(self, batch):
        """Make predictions with probability scores.
        
        Args:
            batch (dict): Dictionary containing model inputs including:
                - signal: Raw signal tensor
                - expected_signal: Expected signal tensor
                - enc_kmers: Encoded k-mers tensor
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(batch)
            probabilities = torch.softmax(outputs, dim=1) #this might need to change to not be soft max?
            predictions = torch.argmax(probabilities, dim=1)
        return predictions, probabilities

# Add this new class for positional encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)
