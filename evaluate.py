import os
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm

from models import ResNet18_ASL
from datasets import get_dataloaders, get_test_loader, get_transforms
from torchvision import datasets
from torch.utils.data import DataLoader

def get_device():
    """
    Get the best available device (MPS for Apple Silicon, CUDA for NVIDIA, else CPU).
    """
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'

def load_model_from_checkpoint(checkpoint_path, num_classes=29, device=None):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        num_classes: Number of classes (29 for ASL)
        device: Device to load model on (defaults to best available)
        
    Returns:
        tuple: (model, checkpoint_dict)
    """
    if device is None:
        device = get_device()
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    ## get policy from checkpoint
    policy = checkpoint.get('policy', None)
    if policy is None:
        ## Try to infer from filename
        if 'T-A' in checkpoint_path:
            policy = 'T-A'
        elif 'T-B' in checkpoint_path:
            policy = 'T-B'
        elif 'T-C' in checkpoint_path:
            policy = 'T-C'
        elif 'S-A' in checkpoint_path:
            policy = 'S-A'
        else:
            policy = 'T-A'  # Default
    
    ## Determine if pretrained based on policy
    pretrained = (policy != 'S-A')
    
    ## Create model
    model = ResNet18_ASL(num_classes=num_classes, pretrained=pretrained, policy=policy)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint

def evaluate_on_dataset(model, dataloader, criterion, device, class_names=None):
    """
    Evaluate model on a dataset.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader for the dataset
        criterion: Loss function
        device: Device to run on
        class_names: Optional list of class names for confusion matrix
        
    Returns:
        dict: Dictionary with 'loss', 'accuracy', 'macro_f1', 'confusion_matrix', 
              'predictions', 'true_labels', 'per_class_metrics'
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    cm = confusion_matrix(all_labels, all_preds)
    
    ## Per-class metrics
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    per_class_accuracy = []
    for i in range(len(class_names) if class_names else len(np.unique(all_labels))):
        class_mask = np.array(all_labels) == i
        if np.sum(class_mask) > 0:
            class_acc = accuracy_score(
                np.array(all_labels)[class_mask],
                np.array(all_preds)[class_mask]
            )
        else:
            class_acc = 0.0
        per_class_accuracy.append(class_acc)
    
    results = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'true_labels': all_labels,
        'probabilities': all_probs,
        'per_class_f1': per_class_f1.tolist(),
        'per_class_accuracy': per_class_accuracy
    }
    
    if class_names:
        results['class_names'] = class_names
    
    return results

def plot_confusion_matrix(cm, class_names, save_path=None, title='Confusion Matrix', figsize=(12, 10)):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix (numpy array)
        class_names: List of class names
        save_path: Path to save figure (optional)
        title: Title for the plot
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    ## Normalize confusion matrix to percentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Handle division by zero
    
    ## Create heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def evaluate_model(checkpoint_path, data_dir, dataset_type='val', 
                   num_classes=29, device=None, class_names=None,
                   save_dir='results', custom_test_dir=None):
    """
    Evaluate a trained model on a dataset.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_dir: Directory containing ASL dataset
        dataset_type: Type of dataset ('val', 'test', 'custom')
        num_classes: Number of classes
        device: Device to run on (defaults to best available)
        class_names: Optional list of class names
        save_dir: Directory to save results
        custom_test_dir: Directory for custom test set (if dataset_type='custom')
        
    Returns:
        dict: Evaluation results
    """
    if device is None:
        device = get_device()
    
    print(f"\n{'='*60}")
    print(f"Evaluating Model: {checkpoint_path}")
    print(f"Dataset: {dataset_type}")
    print(f"Device: {device}")
    print(f"{'='*60}")
    
    ## Load model
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, num_classes, device)
    print(f"Loaded model with policy: {checkpoint.get('policy', 'unknown')}")
    
    ## Get class names
    if class_names is None:
        if dataset_type == 'val':
            _, _, class_names = get_dataloaders(data_dir)
        else:
            ## Try to get from training data
            try:
                _, _, class_names = get_dataloaders(data_dir)
            except:
                ## Fallback: generate generic names
                class_names = [f'Class_{i}' for i in range(num_classes)]
    
    ## Load appropriate dataset
    criterion = nn.CrossEntropyLoss()
    
    if dataset_type == 'val':
        ## get_dataloaders returns (train_loader, val_loader, classes)
        train_loader, val_loader, _ = get_dataloaders(data_dir)
        dataloader = val_loader
        
    elif dataset_type == 'test':
        dataloader = get_test_loader(data_dir, class_names=class_names)
        
    elif dataset_type == 'custom':
        if custom_test_dir is None:
            raise ValueError("custom_test_dir must be provided for custom test set")
        
        ## Load custom test set
        custom_dataset = datasets.ImageFolder(
            root=custom_test_dir,
            transform=get_transforms('test')
        )
        dataloader = DataLoader(custom_dataset, batch_size=32, shuffle=False, num_workers=2)
        
        ## Update class names if available from custom dataset
        if hasattr(custom_dataset, 'classes'):
            class_names = custom_dataset.classes
    elif dataset_type == 'custom_aug':
        if custom_test_dir is None:
            raise ValueError("custom_test_dir must be provided for custom test set")
        
        ## robust transforms (center crop, autocorrect contrast)
        custom_dataset = datasets.ImageFolder(
            root=custom_test_dir,
            transform=get_transforms('custom_test')
        )
        dataloader = DataLoader(custom_dataset, batch_size=32, shuffle=False, num_workers=2)
        
        if hasattr(custom_dataset, 'classes'):
            class_names = custom_dataset.classes
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")
    
    print(f"Evaluating on {len(dataloader.dataset)} samples...")
    
    results = evaluate_on_dataset(model, dataloader, criterion, device, class_names)
    
    print(f"\nResults:")
    print(f"  Loss: {results['loss']:.4f}")
    print(f"  Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Macro F1: {results['macro_f1']:.4f}")
    
    os.makedirs(save_dir, exist_ok=True)
    
    metrics_file = os.path.join(save_dir, f'eval_{dataset_type}_{os.path.basename(checkpoint_path).replace(".pth", "")}.json')
    metrics_dict = {
        'checkpoint': checkpoint_path,
        'dataset_type': dataset_type,
        'loss': results['loss'],
        'accuracy': results['accuracy'],
        'macro_f1': results['macro_f1'],
        'per_class_f1': results['per_class_f1'],
        'per_class_accuracy': results['per_class_accuracy'],
        'class_names': class_names
    }
    with open(metrics_file, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"Metrics saved to {metrics_file}")
    
    ## Plot and save confusion matrix
    cm_save_path = os.path.join(save_dir, 'confusion_matrices', 
                                f'cm_{dataset_type}_{os.path.basename(checkpoint_path).replace(".pth", "")}.png')
    plot_confusion_matrix(results['confusion_matrix'], class_names, 
                         save_path=cm_save_path,
                         title=f'Confusion Matrix - {dataset_type.upper()} Set')
    
    return results

def compare_models(checkpoint_paths, data_dir, dataset_type='val', 
                   num_classes=29, device=None, save_dir='results'):
    """
    Compare multiple models on the same dataset.
    
    Args:
        checkpoint_paths: List of checkpoint paths or dict mapping policy names to paths
        data_dir: Directory containing ASL dataset
        dataset_type: Type of dataset ('val', 'test', 'custom')
        num_classes: Number of classes
        device: Device to run on (defaults to best available)
        save_dir: Directory to save results
        
    Returns:
        dict: Comparison results
    """
    if device is None:
        device = get_device()
    
    print(f"\n{'='*60}")
    print(f"Comparing Models on {dataset_type} set")
    print(f"Device: {device}")
    print(f"{'='*60}")
    
    ## Get class names
    _, _, class_names = get_dataloaders(data_dir)
    
    if isinstance(checkpoint_paths, list):
        checkpoint_dict = {f'model_{i}': path for i, path in enumerate(checkpoint_paths)}
    else:
        checkpoint_dict = checkpoint_paths
    
    comparison_results = {}
    
    for policy_name, checkpoint_path in checkpoint_dict.items():
        print(f"\nEvaluating {policy_name}...")
        results = evaluate_model(
            checkpoint_path=checkpoint_path,
            data_dir=data_dir,
            dataset_type=dataset_type,
            num_classes=num_classes,
            device=device,
            class_names=class_names,
            save_dir=save_dir
        )
        comparison_results[policy_name] = {
            'checkpoint': checkpoint_path,
            'accuracy': results['accuracy'],
            'macro_f1': results['macro_f1'],
            'loss': results['loss']
        }
    
    ## Print comparison table
    print(f"\n{'='*60}")
    print("Comparison Summary")
    print(f"{'='*60}")
    print(f"{'Policy':<15} {'Accuracy':<12} {'Macro F1':<12} {'Loss':<10}")
    print("-" * 60)
    for policy_name, results in comparison_results.items():
        print(f"{policy_name:<15} {results['accuracy']:<12.4f} {results['macro_f1']:<12.4f} {results['loss']:<10.4f}")
    
    ## Find best model
    best_policy = max(comparison_results.items(), key=lambda x: x[1]['macro_f1'])
    print(f"\nBest model (by macro-F1): {best_policy[0]} with F1={best_policy[1]['macro_f1']:.4f}")
    
    ## Save comparison
    comparison_file = os.path.join(save_dir, f'comparison_{dataset_type}.json')
    with open(comparison_file, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    print(f"Comparison saved to {comparison_file}")
    
    return comparison_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate ASL model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='./asl-alphabet',
                       help='Directory containing ASL dataset')
    parser.add_argument('--dataset_type', type=str, choices=['val', 'test', 'custom', 'custom_aug'],
                       default='val', help='Type of dataset to evaluate on')
    parser.add_argument('--custom_test_dir', type=str, default=None,
                       help='Directory for custom test set (if dataset_type=custom)')
    parser.add_argument('--num_classes', type=int, default=29,
                       help='Number of classes')
    parser.add_argument('--device', type=str, default=get_device(),
                       help='Device to run on (mps/cuda/cpu)')
    parser.add_argument('--save_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple checkpoints (provide --checkpoints as comma-separated list)')
    parser.add_argument('--checkpoints', type=str, default=None,
                       help='Comma-separated list of checkpoint paths for comparison')
    
    args = parser.parse_args()
    
    if args.compare:
        ## Compare multiple models
        if args.checkpoints:
            checkpoint_list = [cp.strip() for cp in args.checkpoints.split(',')]
        else:
            ## Default: compare all policies
            checkpoint_dir = os.path.dirname(args.checkpoint) if os.path.dirname(args.checkpoint) else 'checkpoints'
            checkpoint_list = [
                os.path.join(checkpoint_dir, f'policy_{p}_best.pth')
                for p in ['T-A', 'T-B', 'T-C', 'S-A']
            ]
            ## Filter to only existing checkpoints
            checkpoint_list = [cp for cp in checkpoint_list if os.path.exists(cp)]
        
        if not checkpoint_list:
            print("No checkpoints found for comparison")
        else:
            compare_models(
                checkpoint_paths=checkpoint_list,
                data_dir=args.data_dir,
                dataset_type=args.dataset_type,
                num_classes=args.num_classes,
                device=args.device,
                save_dir=args.save_dir
            )
    else:
        ## Evaluate single model
        evaluate_model(
            checkpoint_path=args.checkpoint,
            data_dir=args.data_dir,
            dataset_type=args.dataset_type,
            num_classes=args.num_classes,
            device=args.device,
            save_dir=args.save_dir,
            custom_test_dir=args.custom_test_dir
        )

