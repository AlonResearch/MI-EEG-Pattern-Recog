import mne
import numpy as np
from pathlib import Path

def preprocess_to_numpy(sub_id, source_dir, deriv_dir, target_fs=128):
    source_path = Path(source_dir) / sub_id
    deriv_path = Path(deriv_dir) / sub_id
    deriv_path.mkdir(parents=True, exist_ok=True)

    all_data, all_labels = [], []
    cnt_files = list(source_path.rglob("*.cnt"))

    for cnt_path in cnt_files:
        try:
            raw = mne.io.read_raw_cnt(cnt_path, preload=True, verbose=False)
            raw.drop_channels(['HEO', 'M2', 'VEO', 'EMG1', 'EMG2'], on_missing='ignore')
            raw.set_eeg_reference('average', projection=False, verbose=False)
            raw.filter(7, 35, verbose=False)
            raw.resample(target_fs, verbose=False)

            if "-motorimagery_" in cnt_path.name:
                events, event_id = mne.events_from_annotations(raw, verbose=False)
                # Filter for your specific triggers (e.g., '1', '2')
                picks = {k: v for k, v in event_id.items() if k in ['1', '2']}
                epochs = mne.Epochs(raw, events, event_id=picks, tmin=0, tmax=4.0, 
                                    baseline=None, preload=True, verbose=False)
                
                # Map labels: Original '1' -> 2 (Hand), '2' -> 1 (Elbow)
                all_data.append(epochs.get_data(copy=True))
                mapped = np.where(epochs.events[:, -1] == event_id.get('1'), 2, 1)
                all_labels.append(mapped)

            elif "-rest_" in cnt_path.name:
                data = raw.get_data()
                trial_samples = int(4 * target_fs)
                n_trials = data.shape[1] // trial_samples
                rest_chunks = [data[:, i*trial_samples:(i+1)*trial_samples] for i in range(n_trials)]
                all_data.append(np.array(rest_chunks))
                all_labels.append(np.zeros(n_trials))

        except Exception as e:
            print(f"Error on {cnt_path.name}: {e}")

    if all_data:
        # Save as high-performance NumPy files
        np.save(deriv_path / "data.npy", np.concatenate(all_data, axis=0))
        np.save(deriv_path / "labels.npy", np.concatenate(all_labels, axis=0))
        print(f"✅ {sub_id} processed and saved to {deriv_path}")