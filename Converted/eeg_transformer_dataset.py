import torch
from torch.utils.data import Dataset


class EEGDataset(Dataset):
    """
    Custom Dataset for EEG data with per-channel z-score normalisation
    and on-the-fly EEG-specific augmentations.

    Expected data shape: (Trials, Channels, Time)
    """

    def __init__(self, data, labels, augment=False, cfg=None):
        """
        Args:
            data:    torch.Tensor of shape (N, Channels, Time)
            labels:  torch.Tensor of shape (N,)
            augment: bool – whether to apply augmentation (training only)
            cfg:     NotebookConfig instance for augmentation parameters
        """
        self.data = data
        self.labels = labels
        self.augment = augment
        self.cfg = cfg

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]   # (Channels, Time)
        y = self.labels[idx]

        # ── 1. Per-channel z-score normalisation (always applied) ──────────
        # Each channel is independently normalised to zero mean and unit
        # variance along the time axis.  This prevents cross-channel scale
        # differences (common in raw EEG) from masking the discriminative
        # mu/beta ERD/ERS patterns.
        mean = x.mean(dim=-1, keepdim=True)            # (C, 1)
        std  = x.std(dim=-1, keepdim=True).clamp(min=1e-8)  # avoid /0
        x = (x - mean) / std

        # ── 2. Augmentations (training only) ───────────────────────────────
        if self.augment and self.cfg and self.cfg.augment_enabled:
            if torch.rand(1).item() < self.cfg.augment_prob:
                x = self._apply_augmentations(x)

        return x, y

    # ── Augmentation helpers ──────────────────────────────────────────────

    def _apply_augmentations(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a random subset of EEG-specific augmentations."""

        # 1. Channel Dropout — randomly zero out 1-3 channels
        if getattr(self.cfg, "augment_channel_dropout", True):
            if torch.rand(1).item() < 0.3:
                n_drop = torch.randint(1, 4, (1,)).item()  # 1-3 channels
                drop_idx = torch.randperm(x.size(0))[:n_drop]
                x = x.clone()
                x[drop_idx] = 0.0

        # 2. Frequency Masking — zero out a random frequency band via FFT
        if getattr(self.cfg, "augment_freq_mask", True):
            if torch.rand(1).item() < 0.3:
                x = self._frequency_mask(x)

        # 3. Time Shift — circular shift ±20 samples
        if getattr(self.cfg, "augment_time_shift", True):
            if torch.rand(1).item() < 0.3:
                shift = torch.randint(-20, 21, (1,)).item()
                x = torch.roll(x, shifts=shift, dims=-1)

        # 4. Segmentation & Recombination — swap two random temporal segments
        if getattr(self.cfg, "augment_segment_recomb", True):
            if torch.rand(1).item() < 0.2:
                x = self._segment_recombination(x)

        # 5. Random Amplitude Scaling (existing, refined)
        if self.cfg.augment_scaling_range > 0:
            scale = 1.0 + (torch.rand(1).item() * 2 - 1) * self.cfg.augment_scaling_range
            x = x * scale

        # 6. Additive Gaussian Noise (existing)
        if self.cfg.augment_gaussian_std > 0:
            noise = torch.randn_like(x) * self.cfg.augment_gaussian_std
            x = x + noise

        return x

    def _frequency_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Zero out a contiguous band in the frequency domain."""
        T = x.size(-1)
        X_fft = torch.fft.rfft(x, dim=-1)
        n_freq = X_fft.size(-1)

        # Mask width: 5-15% of frequency bins
        mask_width = max(1, int(n_freq * (0.05 + torch.rand(1).item() * 0.10)))
        start = torch.randint(0, max(1, n_freq - mask_width), (1,)).item()

        X_fft_masked = X_fft.clone()
        X_fft_masked[..., start : start + mask_width] = 0.0

        return torch.fft.irfft(X_fft_masked, n=T, dim=-1)

    def _segment_recombination(self, x: torch.Tensor) -> torch.Tensor:
        """Swap two random temporal segments of equal length."""
        T = x.size(-1)
        seg_len = T // 4  # each segment ≈ 25% of total duration

        a_start = torch.randint(0, T - seg_len, (1,)).item()
        b_start = torch.randint(0, T - seg_len, (1,)).item()

        x = x.clone()
        tmp = x[..., a_start : a_start + seg_len].clone()
        x[..., a_start : a_start + seg_len] = x[..., b_start : b_start + seg_len]
        x[..., b_start : b_start + seg_len] = tmp
        return x


class SlidingWindowDataset(Dataset):
    """
    Wraps an existing (N, C, T) tensor extracting sliding windows at
    training time.  This effectively multiplies the dataset size by the
    number of windows that fit in each trial.

    At inference/validation time use the standard EEGDataset (full trial).
    """

    def __init__(self, data, labels, window_size: int, stride: int,
                 augment: bool = False, cfg=None):
        """
        Args:
            data:        (N, C, T) tensor
            labels:      (N,) tensor
            window_size: sub-window length in samples (e.g. 700 out of 800)
            stride:      step between consecutive windows (e.g. 50)
            augment:     passed to inner EEGDataset for per-window augmentation
            cfg:         NotebookConfig
        """
        self.data = data
        self.labels = labels
        self.window_size = window_size
        self.cfg = cfg
        self.augment = augment

        T = data.size(-1)
        self._windows_per_trial = max(1, (T - window_size) // stride + 1)

        # Pre-compute (trial_idx, start) pairs
        self._index_map = []
        for trial_idx in range(len(data)):
            for w in range(self._windows_per_trial):
                start = w * stride
                self._index_map.append((trial_idx, start))

        # Reuse EEGDataset logic for normalisation + augmentation on each window
        self._inner = EEGDataset(data, labels, augment=augment, cfg=cfg)

    def __len__(self):
        return len(self._index_map)

    def __getitem__(self, idx):
        trial_idx, start = self._index_map[idx]
        end = start + self.window_size

        x = self.data[trial_idx][:, start:end]  # (C, window_size)
        y = self.labels[trial_idx]

        # Apply normalisation + augmentation
        mean = x.mean(dim=-1, keepdim=True)
        std  = x.std(dim=-1, keepdim=True).clamp(min=1e-8)
        x = (x - mean) / std

        if self.augment and self.cfg and self.cfg.augment_enabled:
            if torch.rand(1).item() < self.cfg.augment_prob:
                x = self._inner._apply_augmentations(x)

        return x, y
