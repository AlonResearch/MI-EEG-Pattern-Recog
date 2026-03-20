import torch

def torch_accuracy_score(y_true, y_pred):
    """Calculates accuracy using PyTorch tensors on the GPU."""
    if y_true.numel() == 0:
        return 0.0
    return (y_true == y_pred).float().mean().item()

def torch_f1_score(y_true, y_pred, num_classes=3):
    """Calculates Macro F1 Score using PyTorch tensors on the GPU."""
    if y_true.numel() == 0:
        return 0.0
        
    f1s = []
    for c in range(num_classes):
        tp = ((y_true == c) & (y_pred == c)).sum().float()
        fp = ((y_true != c) & (y_pred == c)).sum().float()
        fn = ((y_true == c) & (y_pred != c)).sum().float()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1s.append(f1)
        
    return torch.stack(f1s).mean().item()

def calculate_all_metrics(y_true, y_pred, num_classes=3, class_names=None):
    """Calculates comprehensive metrics and returns a flat dictionary."""
    if y_true.numel() == 0:
        return {}

    metrics = {}
    
    # Overall Accuracy (Global)
    overall_acc = (y_true == y_pred).float().mean().item()
    metrics["overall_accuracy"] = overall_acc
    metrics["micro_f1"] = overall_acc  # Micro F1 is identical to accuracy in multiclass

    # Per-class metrics
    recalls = []
    f1s = []
    
    for c in range(num_classes):
        name = class_names[c].lower() if class_names and c < len(class_names) else f"class_{c}"
        
        tp = ((y_true == c) & (y_pred == c)).sum().float()
        fp = ((y_true != c) & (y_pred == c)).sum().float()
        fn = ((y_true == c) & (y_pred != c)).sum().float()
        
        precision = (tp / (tp + fp + 1e-8)).item()
        recall = (tp / (tp + fn + 1e-8)).item()
        f1 = (2 * precision * recall / (precision + recall + 1e-8))
        
        metrics[f"precision_{name}"] = precision
        metrics[f"recall_{name}"] = recall
        metrics[f"f1_{name}"] = f1
        metrics[f"acc_{name}"] = recall # In this context, per-class accuracy is recall
        
        recalls.append(recall)
        f1s.append(f1)

    metrics["balanced_accuracy"] = sum(recalls) / len(recalls)
    metrics["macro_f1"] = sum(f1s) / len(f1s)
    
    return metrics
