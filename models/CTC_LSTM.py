import torch.nn as nn
import torch
import numpy as np
import os
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from dataclasses import dataclass
from typing import Dict, List, Optional

'''
Priority	Change	                                            Effort	    Impact
1	        Position-aware Dorado fusion (cross-attention)	    Medium	    High
2	        Deeper signal encoder (residual blocks)	            Medium	    Medium-High
3	        More LSTM layers (3+)	                            Trivial	    Medium
4	        Focal loss on focus head	                        Small	    Medium
5	        Attention-pooled focus head	                        Small	    Small-Medium
6	        Additional dropout sites	                        Trivial	    Small


#
Sharpening suggestions: 
Q1A - Sharpening - The best lever is to reduce the signal kernel size from 5 to 3 (model_sig_kernel_size = 3). This tightens the receptive field per residual block, forcing the model to make more localized decisions. You can compensate by adding 1-2 more residual blocks (model_sig_res_blocks = 5 or 6) to maintain total capacity without widening each step's field of view.
Q1A - Alternatively, you could add a positional encoding to the signal frames before the LSTM so the model has an explicit sense of "which frame am I at" rather than relying solely on convolution patterns to infer position.


'''

def swish(x):
    return x * torch.sigmoid(x)

class ResidualConvBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        y = swish(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return swish(y + residual)

def compute_augmentation_curriculum_scale(epoch_0indexed: int, delay_epochs: int, ramp_epochs: int) -> float:
    """
    Piecewise schedule for augmentation strength in [0, 1] (used independently for focus vs non-focus).
    - Epochs < delay_epochs: scale = 0.
    - Next ramp_epochs epochs: linear ramp (first post-delay epoch = 1/ramp).
    - ramp_epochs <= 0: full scale (1.0) immediately after delay.
    """
    e = int(epoch_0indexed)
    d = max(0, int(delay_epochs))
    r = max(0, int(ramp_epochs))
    if e < d:
        return 0.0
    if r <= 0:
        return 1.0
    progress = e - d
    if progress >= r:
        return 1.0
    return float(progress + 1) / float(r)


# Backward-compatible alias
compute_focus_curriculum_scale = compute_augmentation_curriculum_scale


class ModelDataset(Dataset):
    def __init__(
        self,
        chunk_file,
        use_five_class=False,
        training=False,
        noise_level=0,
        mask_focus_base=False,
        debug_print_samples=False,
        debug_max_print=1,
        # Non-focus Dorado corruption (all positions except signal focus), by chunk label:
        #   dna = label 0, xna = label 1
        nonfocus_mutate_prob_dna=0.0,
        nonfocus_mask_prob_dna=0.0,
        nonfocus_mutate_prob_xna=0.0,
        nonfocus_mask_prob_xna=0.0,
        # Focus Dorado corruption (training): mask is applied first; mutate only if not masked.
        focus_mask_prob_dna=1.0,
        focus_mutate_prob_dna=0.0,
        focus_mask_prob_xna=1.0,
        focus_mutate_prob_xna=0.0,
        # If True, DNA chunks (label 0) may mutate focus to X as well as A/C/G/T.
        focus_mutate_include_x_on_dna=False,
        # When training=False: if True, always mask focus (legacy eval view); if False, show Dorado at focus.
        eval_mask_focus=True,
        # Shared doubles for DataLoader workers (multiprocessing); updated each epoch from main process.
        focus_aug_scale_shared=None,
        nonfocus_aug_scale_shared=None,
        # MDLM-style non-focus corruption: multiply mutate/mask probs by t~dist each sample (training only).
        # False => legacy fixed rates (backward compatible).
        nonfocus_mdlm_variable_t=False,
        nonfocus_mdlm_t_distribution="uniform",  # "uniform" | "beta"
        nonfocus_mdlm_beta_a=1.0,
        nonfocus_mdlm_beta_b=1.0,
        nonfocus_mdlm_t_min=0.0,
        nonfocus_mdlm_t_max=1.0,
    ):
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
      # Debug controls
        self.debug_print_samples = debug_print_samples
        self.debug_max_print = int(debug_max_print)
        self._debug_print_count = 0

        # Non-focus rates (curriculum scales these in __getitem__ via _get_nonfocus_aug_scale)
        self.nonfocus_mutate_prob_dna_base = float(nonfocus_mutate_prob_dna)
        self.nonfocus_mask_prob_dna_base = float(nonfocus_mask_prob_dna)
        self.nonfocus_mutate_prob_xna_base = float(nonfocus_mutate_prob_xna)
        self.nonfocus_mask_prob_xna_base = float(nonfocus_mask_prob_xna)

        self.focus_mask_prob_dna = float(focus_mask_prob_dna)
        self.focus_mutate_prob_dna = float(focus_mutate_prob_dna)
        self.focus_mask_prob_xna = float(focus_mask_prob_xna)
        self.focus_mutate_prob_xna = float(focus_mutate_prob_xna)
        self.focus_mutate_include_x_on_dna = bool(focus_mutate_include_x_on_dna)
        self.eval_mask_focus = bool(eval_mask_focus)

        self.nonfocus_mdlm_variable_t = bool(nonfocus_mdlm_variable_t)
        self.nonfocus_mdlm_t_distribution = str(nonfocus_mdlm_t_distribution or "uniform").lower().strip()
        self.nonfocus_mdlm_beta_a = max(1e-6, float(nonfocus_mdlm_beta_a))
        self.nonfocus_mdlm_beta_b = max(1e-6, float(nonfocus_mdlm_beta_b))
        self.nonfocus_mdlm_t_min = float(nonfocus_mdlm_t_min)
        self.nonfocus_mdlm_t_max = float(nonfocus_mdlm_t_max)

        self._focus_aug_scale_shared = focus_aug_scale_shared
        self._nonfocus_aug_scale_shared = nonfocus_aug_scale_shared
        self._focus_aug_scale_static = 1.0
        self._nonfocus_aug_scale_static = 1.0

    def _get_focus_aug_scale(self) -> float:
        if self._focus_aug_scale_shared is not None:
            return float(self._focus_aug_scale_shared.value)
        return float(self._focus_aug_scale_static)

    def _get_nonfocus_aug_scale(self) -> float:
        if self._nonfocus_aug_scale_shared is not None:
            return float(self._nonfocus_aug_scale_shared.value)
        return float(self._nonfocus_aug_scale_static)

    def set_augmentation_curriculum(self, focus_scale: float, nonfocus_scale: Optional[float] = None) -> None:
        """Set independent curriculum scales in [0,1] for focus vs non-focus Dorado corruption (worker-safe via shared refs)."""
        fs = max(0.0, min(1.0, float(focus_scale)))
        nfs = fs if nonfocus_scale is None else max(0.0, min(1.0, float(nonfocus_scale)))
        if self._focus_aug_scale_shared is not None:
            self._focus_aug_scale_shared.value = fs
        else:
            self._focus_aug_scale_static = fs
        if self._nonfocus_aug_scale_shared is not None:
            self._nonfocus_aug_scale_shared.value = nfs
        else:
            self._nonfocus_aug_scale_static = nfs
        # Non-focus effective probs are recomputed in __getitem__ from *_base * _get_nonfocus_aug_scale()

    def _sample_nonfocus_mdlm_t(self) -> float:
        """Sample corruption level t in [t_min, t_max] for MDLM-style non-focus scaling."""
        lo = max(0.0, min(1.0, float(self.nonfocus_mdlm_t_min)))
        hi = max(0.0, min(1.0, float(self.nonfocus_mdlm_t_max)))
        if hi < lo:
            lo, hi = hi, lo
        if hi <= lo:
            return float(lo)
        dist = self.nonfocus_mdlm_t_distribution
        if dist == "beta":
            u = float(np.random.beta(self.nonfocus_mdlm_beta_a, self.nonfocus_mdlm_beta_b))
        else:
            u = float(np.random.uniform(0.0, 1.0))
        return float(lo + (hi - lo) * u)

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

    def _convert_seq_to_string(self, seq_array):
        """Convert numeric sequence array to string."""
        idx_to_base = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'X'}
        return ''.join(idx_to_base[x] for x in seq_array if x != -1)

    def _tokens_to_string(self, toks):
        # 0=PAD, 1=A, 2=C, 3=G, 4=T, 5=X, 6=N
        tok_to_base = {0: '_', 1: 'A', 2: 'C', 3: 'G', 4: 'T', 5: 'X', 6: 'N', 7: 'M'}        
        return ''.join(tok_to_base.get(int(t), '?') for t in toks)

    def __getitem__(self, idx):
        # Signal processing (shape: batch, channels, length)
        sig = torch.from_numpy(self.sigs[idx].copy()).float()  # .copy() ensures writable array (mmap_mode='r' compat; matches Transformer_w_kmer.py)
        
        # Reshape to (channels=1, length)
        sig = sig.reshape(1, -1)  # First reshape for single example
        
        # Add noise to signal during training
        sig = self._apply_noise(sig)  # Apply noise augmentation if in training mode
        
        # Get signal length dynamically
        signal_length = sig.shape[1]  # Get length from the signal tensor
        seq_len = int(self.seq_lens[idx])
        before_context = int(self.kmer_context_bases[0])
        after_context = int(self.kmer_context_bases[1])

        # Base mapping for model I/O (non-CTC blank space)
        # 1=A, 2=C, 3=G, 4=T, 5=X, 6=N, 0=PAD
        dna_to_tok = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
        MASK_TOK = 7
        UNK_TOK = 6

        # Mapping-domain center index (same as ConvLSTM)
        signal_center = signal_length // 2
        center_pos = int(np.searchsorted(self.seq_mappings[idx][:seq_len + 1], signal_center, side="right"))
        center_pos = max(1, min(center_pos, seq_len))  # was: max(0, min(..., seq_len - 1))
        # Convert to full-sequence index (ConvLSTM-style offset)
        focus_idx_full = int(center_pos + before_context - 1)

        # Input sequence uses full context window
        full_len = seq_len + before_context + after_context
        raw_seq_full = self.seqs[idx][:full_len].copy()
        input_arr = raw_seq_full.copy()

        # Pre-mask Dorado/basecall center base from full input sequence
        if 0 <= focus_idx_full < len(raw_seq_full) and raw_seq_full[focus_idx_full] != -1:
            raw_basecall_center_base = int(raw_seq_full[focus_idx_full])  # 0=A,1=C,2=G,3=T,4=X
        else:
            raw_basecall_center_base = -1


        # Optional corruption on non-focus positions (per label; scaled by non-focus curriculum)
        is_xna_chunk = int(self.labels[idx]) == 1
        nfs = self._get_nonfocus_aug_scale()
        if is_xna_chunk:
            eff_sub = float(self.nonfocus_mutate_prob_xna_base) * nfs
            eff_mask_extra = float(self.nonfocus_mask_prob_xna_base) * nfs
        else:
            eff_sub = float(self.nonfocus_mutate_prob_dna_base) * nfs
            eff_mask_extra = float(self.nonfocus_mask_prob_dna_base) * nfs
        mdlm_t = 1.0
        if self.training and self.nonfocus_mdlm_variable_t:
            mdlm_t = self._sample_nonfocus_mdlm_t()
            eff_sub *= mdlm_t
            eff_mask_extra *= mdlm_t
        if self.training and seq_len > 0 and (eff_sub > 0.0 or eff_mask_extra > 0.0):
            valid_pos = np.where(input_arr != -1)[0]
            if valid_pos.size > 0:
                # never corrupt the focus position; keep task definition stable
                valid_pos = valid_pos[valid_pos != focus_idx_full]

                # random substitutions among A/C/G/T (0..3)
                if eff_sub > 0.0 and valid_pos.size > 0:
                    sub_mask = np.random.rand(valid_pos.size) < eff_sub
                    sub_pos = valid_pos[sub_mask]
                    for pos in sub_pos:
                        orig = int(input_arr[pos])
                        if orig in (0, 1, 2, 3):
                            choices = [0, 1, 2, 3]
                            choices.remove(orig)
                            input_arr[pos] = np.random.choice(choices)

                # extra random masking (besides focus handling below)
                if eff_mask_extra > 0.0 and valid_pos.size > 0:
                    mask_mask = np.random.rand(valid_pos.size) < eff_mask_extra
                    mask_pos = valid_pos[mask_mask]
                    input_arr[mask_pos] = -2

        # Focus-position Dorado corruption (training): mask (priority) or random mutate
        if seq_len > 0 and 0 <= focus_idx_full < len(input_arr) and input_arr[focus_idx_full] != -1:
            if self.training:
                p_mask_b = self.focus_mask_prob_xna if is_xna_chunk else self.focus_mask_prob_dna
                p_mut_b = self.focus_mutate_prob_xna if is_xna_chunk else self.focus_mutate_prob_dna
                fs = self._get_focus_aug_scale()
                p_mask = max(0.0, min(1.0, float(p_mask_b) * fs))
                p_mut = max(0.0, min(1.0, float(p_mut_b) * fs))
                r = np.random.rand()
                if r < p_mask:
                    input_arr[focus_idx_full] = -2  # dedicated mask sentinel
                elif np.random.rand() < p_mut:
                    orig = int(input_arr[focus_idx_full])
                    if is_xna_chunk or self.focus_mutate_include_x_on_dna:
                        pool = [0, 1, 2, 3, 4]
                    else:
                        pool = [0, 1, 2, 3]
                    pool = [x for x in pool if x != orig]
                    if pool:
                        input_arr[focus_idx_full] = int(np.random.choice(pool))
            elif self.eval_mask_focus:
                input_arr[focus_idx_full] = -2

        # Dorado sequence tokens (input feature) with center masked
        dorado_tokens = []
        for b in input_arr:
            if b == -1:
                continue
            if b == -2:
                dorado_tokens.append(MASK_TOK)  # dedicated MASK token
            else:
                dorado_tokens.append(dna_to_tok.get(int(b), UNK_TOK))
        dorado_seq_tokens = torch.tensor(dorado_tokens, dtype=torch.long)


        # Mapped target region extracted from full sequence using context offset
        # ConvLSTM correspondence: mapped i -> full (i + before_context - 1)
        target_start = max(0, before_context) #was before_context-1
        target_end = target_start + seq_len
        target_arr = self.seqs[idx][target_start:target_end].copy()

        # focus in mapped target is center_pos
        if int(self.labels[idx]) == 1 and seq_len > 0 and (center_pos - 1) < len(target_arr) and target_arr[center_pos - 1] != -1:
            target_arr[center_pos -1] = 4  # X in your encoding

        target_tokens = []
        for b in target_arr:
            if b == -1:
                continue
            target_tokens.append(dna_to_tok.get(int(b), 6))
        target_seq_tokens = torch.tensor(target_tokens, dtype=torch.long)
        target_length = torch.tensor(len(target_tokens), dtype=torch.long)

        # Focus-base metadata for masked-center tracking.
        center_idx_target = center_pos - 1  # center_pos is 1-indexed in mapped domain

        if (
            len(target_arr) == 0
            or center_idx_target < 0
            or center_idx_target >= len(target_arr)
            or target_arr[center_idx_target] == -1
        ):
            focus_target_index = -1
            focus_target_token = 0
        else:
            focus_target_index = int(np.sum(target_arr[:center_idx_target + 1] != -1) - 1)
            focus_target_token = int(dna_to_tok.get(int(target_arr[center_idx_target]), 6))
        if self.debug_print_samples and self._debug_print_count < self.debug_max_print:
            nfs_d = self._get_nonfocus_aug_scale()
            _dna_s = float(self.nonfocus_mutate_prob_dna_base) * nfs_d
            _dna_m = float(self.nonfocus_mask_prob_dna_base) * nfs_d
            _xna_s = float(self.nonfocus_mutate_prob_xna_base) * nfs_d
            _xna_mm = float(self.nonfocus_mask_prob_xna_base) * nfs_d
            _mdlm = f" mdlm_t={mdlm_t:.3f}" if (self.training and self.nonfocus_mdlm_variable_t) else ""
            print(
                f"[CTC-Debug] idx={idx} label={int(self.labels[idx])} seq_len={seq_len} center_pos={center_pos} "
                f"nonfocus(mut,mask) dna=({_dna_s:.3f},{_dna_m:.3f}) xna=({_xna_s:.3f},{_xna_mm:.3f}){_mdlm}"
            )
            print(f"[CTC-Debug] input(masked) : {self._tokens_to_string(dorado_tokens)}")
            print(f"[CTC-Debug] target        : {self._tokens_to_string(target_tokens)}")
            self._debug_print_count += 1

        if self.debug_print_samples and self._debug_print_count < self.debug_max_print:
            m = self.seq_mappings[idx][:seq_len + 1]
            map_min = int(m.min()) if len(m) else -1
            map_max = int(m.max()) if len(m) else -1
            map_str = ",".join(str(int(x)) for x in m.tolist())

            debug_blob = (
                f"\n[CTC-DEBUG-BEGIN]\n"
                f"idx={idx} label={int(self.labels[idx])} seq_len={seq_len} "
                f"signal_center={signal_center} center_pos={center_pos} "
                f"focus_idx_full={focus_idx_full} before_ctx={before_context} after_ctx={after_context}\n"
                f"input(masked)={self._tokens_to_string(dorado_tokens)}\n"
                f"target={self._tokens_to_string(target_tokens)}\n"
                f"mappings_minmax=({map_min},{map_max}) signal_length={signal_length}\n"
                f"mappings_full=[{map_str}]\n"
                f"[CTC-DEBUG-END]\n"
            )
            print(debug_blob, flush=True)
            self._debug_print_count += 1

        return {
            "signal": sig,                               # (1, L)
            "dorado_seq_tokens": dorado_seq_tokens,      # (S,)
            "target_seq_tokens": target_seq_tokens,      # (U,)
            "target_length": target_length,              # ()
            "raw_basecall_center_base": torch.tensor(raw_basecall_center_base, dtype=torch.long),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "read_focus_base": torch.tensor(int(self.read_focus_bases[idx]), dtype=torch.long),
            "focus_target_index": torch.tensor(focus_target_index, dtype=torch.long),
            "focus_target_token": torch.tensor(focus_target_token, dtype=torch.long),
            "read_id": self.read_ids[idx],
        }


def ctc_collate_fn(batch):
    # signals
    signals = torch.stack([x["signal"] for x in batch], dim=0)  # (B,1,L)

    # pad dorado inputs
    dorado_lens = torch.tensor([len(x["dorado_seq_tokens"]) for x in batch], dtype=torch.long)
    max_s = int(dorado_lens.max().item())
    dorado = torch.zeros(len(batch), max_s, dtype=torch.long)  # PAD=0
    for i, x in enumerate(batch):
        s = x["dorado_seq_tokens"]
        dorado[i, : len(s)] = s

    # CTC targets: concatenate
    target_lengths = torch.tensor([int(x["target_length"]) for x in batch], dtype=torch.long)
    targets = torch.cat([x["target_seq_tokens"] for x in batch], dim=0).long()

    return {
        "signal": signals,
        "dorado_seq_tokens": dorado,
        "dorado_input_lengths": dorado_lens,
        "targets": targets,
        "label": torch.stack([x["label"] for x in batch], dim=0),
        "read_focus_base": torch.stack([x["read_focus_base"] for x in batch], dim=0),
        "target_lengths": target_lengths,
        "raw_basecall_center_base": torch.stack([x["raw_basecall_center_base"] for x in batch], dim=0),
        "focus_target_index": torch.stack([x["focus_target_index"] for x in batch], dim=0),
        "focus_target_token": torch.stack([x["focus_target_token"] for x in batch], dim=0),
        "read_id": [x["read_id"] for x in batch],
    }

class ModelClass(nn.Module):
    def __init__(self, config):
        super().__init__()
        conv_channels = config.get("conv_channels", 16)
        lstm_dim = config.get("lstm_dim", 128)
        lstm_bidirectional = bool(config.get("lstm_bidirectional", True))
        num_lstm_layers = config.get("lstm_num_layers", 1)
        dropout = config.get("dropout", 0.3)
        self.zero_seq_input_branch = bool(config.get("zero_seq_input_branch", False))

        # CTC vocab: 0=<blank>, 1=A, 2=C, 3=G, 4=T, 5=X
        self.ctc_vocab_size = config.get("ctc_vocab_size", 6)

        # Dorado input vocab example: 0=PAD, 1=A, 2=C, 3=G, 4=T, 5=X, 6=N
        dorado_vocab_size = config.get("dorado_vocab_size", 8)
        dorado_embed_dim = config.get("dorado_embed_dim", 32)
        dorado_hidden = config.get("dorado_hidden", 64)

        # Signal encoder (raw signal only): stem -> downsample projection -> residual stack
        sig_kernel = int(config.get("sig_kernel_size", 5))
        sig_res_blocks = int(config.get("sig_res_blocks", 4))

        self.sig_stem = nn.Conv1d(1, conv_channels, kernel_size=sig_kernel, padding=sig_kernel // 2)
        self.sig_stem_bn = nn.BatchNorm1d(conv_channels)

        self.sig_proj = nn.Conv1d(
            conv_channels,
            lstm_dim,
            kernel_size=sig_kernel,
            stride=2,
            padding=sig_kernel // 2,
        )
        self.sig_proj_bn = nn.BatchNorm1d(lstm_dim)

        self.sig_res_blocks = nn.ModuleList(
            [ResidualConvBlock1D(lstm_dim, kernel_size=sig_kernel) for _ in range(sig_res_blocks)]
        )
        # Dorado sequence encoder (no seq_mapping required)
        self.dorado_embed = nn.Embedding(dorado_vocab_size, dorado_embed_dim, padding_idx=0)
        self.dorado_lstm = nn.LSTM(
            input_size=dorado_embed_dim,
            hidden_size=dorado_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=lstm_bidirectional,
        )

        # Position-aware fusion: signal frames attend to Dorado token states
        attn_heads = int(config.get("dorado_attn_heads", 4))
        self.use_dorado_cross_attn = attn_heads > 0

        # Project Dorado BiLSTM states/features to lstm_dim for both paths
        self.dorado_proj = nn.Linear(2 * dorado_hidden, lstm_dim)

        if self.use_dorado_cross_attn:
            if lstm_dim % attn_heads != 0:
                raise ValueError(
                    f"lstm_dim ({lstm_dim}) must be divisible by dorado_attn_heads ({attn_heads})."
                )
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=lstm_dim,
                num_heads=attn_heads,
                batch_first=True,
            )
        else:
            self.cross_attn = None  # fallback path uses global mean pooling (no attention)

        # Fuse signal features with Dorado context (attended or pooled)
        fused_in = lstm_dim + lstm_dim  # signal + dorado-context (both projected to lstm_dim)
        self.merge_conv = nn.Conv1d(fused_in, lstm_dim, kernel_size=1)
        self.merge_bn = nn.BatchNorm1d(lstm_dim)

        # Temporal model for CTC logits
        self.lstm = nn.LSTM(
            input_size=lstm_dim,
            hidden_size=lstm_dim,
            num_layers=num_lstm_layers,
            bidirectional=lstm_bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.ctc_head = nn.Linear(lstm_dim * 2, self.ctc_vocab_size)

        # Auxiliary head for masked focus-base prediction: A,T,G,C,X (5 classes)
        self.focus_head = nn.Linear(lstm_dim * 2, 5)

    def forward(self, batch):
        # signal: (B,1,L), dorado_seq_tokens: (B,S)
        sig = batch["signal"]
        dorado_tokens = batch["dorado_seq_tokens"]

        x = swish(self.sig_stem_bn(self.sig_stem(sig)))
        x = swish(self.sig_proj_bn(self.sig_proj(x)))
        for block in self.sig_res_blocks:
            x = block(x)

        # Dorado token encoder states (packed to skip PAD compute)
        d = self.dorado_embed(dorado_tokens)   # (B,S,E)
        dorado_lens = batch["dorado_input_lengths"].to(dtype=torch.int64, device="cpu")

        d_packed = pack_padded_sequence(
            d,
            dorado_lens,
            batch_first=True,
            enforce_sorted=False,
        )
        d_packed, _ = self.dorado_lstm(d_packed)
        d, _ = pad_packed_sequence(
            d_packed,
            batch_first=True,
            total_length=dorado_tokens.size(1),
        )  # (B,S,2H_d)
                
        T = x.shape[-1]

        if self.use_dorado_cross_attn:
            # Cross-attention path (position-aware)
            d_proj = self.dorado_proj(d)            # (B,S,lstm_dim)
            x_t = x.permute(0, 2, 1)                # (B,T,lstm_dim)

            # Mask PAD tokens in Dorado sequence for attention
            dorado_pad_mask = dorado_tokens.eq(0)   # (B,S), True means PAD/ignore
            all_pad = dorado_pad_mask.all(dim=1)
            if all_pad.any():
                # Avoid all-masked rows causing invalid attention
                dorado_pad_mask = dorado_pad_mask.clone()
                dorado_pad_mask[all_pad, 0] = False

            d_ctx, _ = self.cross_attn(
                query=x_t,                           # (B,T,lstm_dim)
                key=d_proj,                          # (B,S,lstm_dim)
                value=d_proj,                        # (B,S,lstm_dim)
                key_padding_mask=dorado_pad_mask,    # (B,S)
            )                                        # -> (B,T,lstm_dim)

            d_ctx = d_ctx.permute(0, 2, 1)          # (B,lstm_dim,T)
        else:
            # Fallback path (attentionless): global mean pool + broadcast
            d_pool = d.mean(dim=1)                   # (B,2H_d)
            d_pool = self.dorado_proj(d_pool)        # (B,lstm_dim)
            d_ctx = d_pool.unsqueeze(-1).expand(-1, -1, T)  # (B,lstm_dim,T)

        # Optional ablation: remove sequence branch contribution entirely
        if self.zero_seq_input_branch:
            d_ctx = torch.zeros_like(d_ctx)

        z = torch.cat([x, d_ctx], dim=1)            # (B,2*lstm_dim,T)

        z = swish(self.merge_bn(self.merge_conv(z)))
        z = z.permute(2, 0, 1)          # (T,B,2H) after BiLSTM
        z, _ = self.lstm(z)
        z = self.dropout(z)

        ctc_logits = self.ctc_head(z)   # (T,B,C)

        # Focus logits from center time step
        focus_t = z.shape[0] // 2
        focus_logits = self.focus_head(z[focus_t])  # (B,5)

        return {
            "ctc_logits": ctc_logits,
            "focus_logits": focus_logits,
        }
    def predict(self, batch, blank_idx=0):
        self.eval()
        with torch.no_grad():
            out = self.forward(batch)
            logits = out["ctc_logits"]
            log_probs = torch.log_softmax(logits, dim=2)
            frame_tokens = torch.argmax(log_probs, dim=2)

            decoded = []
            for b in range(frame_tokens.shape[1]):
                seq = frame_tokens[:, b].tolist()
                out = []
                prev = None
                for t in seq:
                    if t != blank_idx and t != prev:
                        out.append(t)
                    prev = t
                decoded.append(out)
        return decoded, log_probs
