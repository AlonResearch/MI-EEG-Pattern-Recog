Readme.MD
# Dataset Description: Motor Imagery with Three Classes (Hand, Elbow, Rest)

## Output File Structure
- **File Format**: MATLAB .mat file
- **Current File Name Pattern**: `sub-XXX_eeg200hz.mat` (for example: `sub-011_eeg200hz.mat`)
- **Main Variables**:
  - `all_data`: 3D array of shape [trials, channels, time_points]
  - `all_label`: 1D array of shape [trials] containing class labels

## Data Specifications

### Dimensions & Properties
- **Number of Trials**: 900 (300 Hand, 300 Elbow, 300 Rest)
- **Number of Channels**: 62 (EEG channels without EOG and EMG)
- **Time Points per Trial**: ~800 (4 seconds at 200Hz sampling rate)
- **Classes**:
  - 0: Rest state
  - 1: Elbow movement imagery
  - 2: Hand movement imagery

### Preprocessing Applied
- Common Average Reference (CAR)
- Bandpass filtered: 0 to 40 Hz
- Resampled to 200 Hz
- Artifact removal using AAR (Automatic Artifact Removal)
- 4-second trial segmentation aligned with motor imagery task

## Parameters for Data Loader

```python
# Data loading parameters
batch_size = 64
val_size = 0.1
test_size = 0.1
split_seed = 42

# Data loader function call example
from sklearn.model_selection import train_test_split
import scipy.io as scio

data = scio.loadmat('Datasets/MI3/derivatives/sub-011_eeg200hz.mat')
all_data = data['all_data']  # Shape: [trials, channels, time_points]
all_label = data['all_label'].ravel()  # Shape: [trials]

# Split policy used in updated notebooks:
# stratified train/val/test with val=0.1, test=0.1, seed=42
X_train_val, X_test, y_train_val, y_test = train_test_split(
  all_data,
  all_label,
  test_size=test_size,
  stratify=all_label,
  random_state=split_seed,
)

val_relative = val_size / (1.0 - test_size)
X_train, X_val, y_train, y_val = train_test_split(
  X_train_val,
  y_train_val,
  test_size=val_relative,
  stratify=y_train_val,
  random_state=split_seed,
)

# For PyTorch data loaders (same convention as notebooks)
train_loader = data_loader(X_train, y_train, batch=batch_size, shuffle=True)
val_loader = data_loader(X_val, y_val, batch=batch_size, shuffle=False)
test_loader = data_loader(X_test, y_test, batch=batch_size, shuffle=False)
```

## Current MI3 Label Mapping (0-indexed)

- `0`: Rest state
- `1`: Elbow movement imagery
- `2`: Hand movement imagery

This is the label mapping used across the updated notebooks and report exports.

## Recommended ANN Model Configuration

- **Input Shape**: [batch_size, 1, channels, time_points] for 2D CNN-style models
- **Output Shape**: 3 classes (for Rest, Elbow, Hand)
- **Suggested Architecture**: Temporal-Spatial CNN (like LENet in your script)
  - Temporal convolutions for feature extraction across time
  - Spatial convolutions for relationships between channels
  - Pooling layers to reduce dimensions
  - Fully connected output layer for classification

## Notes for ANN to SNN Conversion
- Ensure ReLU activations are used (compatible with spiking neurons)
- Avoid using batch normalization layers if possible (harder to convert)
- Consider model quantization constraints during training
- Time steps (T) for the SNN: 100 (as in your script)

This dataset is suitable for the LENet architecture in your provided code, which was specifically designed for motor imagery classification tasks.