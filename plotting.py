import os
import json
import matplotlib.pyplot as plt
import numpy as np

def plot_training_curves(history_dict, save_path=None, title='Training Curves', figsize=(15, 5)):
    """
    Plot training and validation curves (loss, accuracy, F1) from training history.
    
    Args:
        history_dict: Dictionary with keys 'train_loss', 'val_loss', 'train_accuracy', 
                     'val_accuracy', 'train_macro_f1', 'val_macro_f1' (lists per epoch)
        save_path: Path to save figure (optional)
        title: Title for the plot
        figsize: Figure size
    """
    epochs = range(1, len(history_dict['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    ## Loss plot
    axes[0].plot(epochs, history_dict['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history_dict['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss Curves', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    ## Accuracy plot
    axes[1].plot(epochs, history_dict['train_accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    axes[1].plot(epochs, history_dict['val_accuracy'], 'r-', label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    ## F1 plot
    axes[2].plot(epochs, history_dict['train_macro_f1'], 'b-', label='Train Macro-F1', linewidth=2)
    axes[2].plot(epochs, history_dict['val_macro_f1'], 'r-', label='Val Macro-F1', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Macro-F1', fontsize=12)
    axes[2].set_title('Macro-F1 Curves', fontsize=14, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0, 1])
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def plot_ablation_comparison(history_files, policy_names, save_path=None, figsize=(15, 10)):
    """
    Plot comparison of all policies side-by-side.
    
    Args:
        history_files: List of paths to history JSON files
        policy_names: List of policy names (e.g., ['T-A', 'T-B', 'T-C', 'S-A'])
        save_path: Path to save figure (optional)
        figsize: Figure size
    """
    ## Load all histories
    histories = []
    for hist_file in history_files:
        with open(hist_file, 'r') as f:
            histories.append(json.load(f))
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    ## Determine max epochs
    max_epochs = max(len(h['train_loss']) for h in histories)
    epochs = range(1, max_epochs + 1)
    
    colors = ['blue', 'red', 'green', 'orange']
    
    ## Loss comparison
    ax = axes[0, 0]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['train_loss']) + 1)
        ax.plot(
            epochs_hist,
            hist['train_loss'],
            label=f'{name} Train',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='-',
        )
        ax.plot(
            epochs_hist,
            hist['val_loss'],
            label=f'{name} Val',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='--',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Loss Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    ## Accuracy comparison
    ax = axes[0, 1]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['train_accuracy']) + 1)
        ax.plot(
            epochs_hist,
            hist['train_accuracy'],
            label=f'{name} Train',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='-',
        )
        ax.plot(
            epochs_hist,
            hist['val_accuracy'],
            label=f'{name} Val',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='--',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    ## F1 comparison
    ax = axes[0, 2]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['train_macro_f1']) + 1)
        ax.plot(
            epochs_hist,
            hist['train_macro_f1'],
            label=f'{name} Train',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='-',
        )
        ax.plot(
            epochs_hist,
            hist['val_macro_f1'],
            label=f'{name} Val',
            linewidth=2,
            alpha=0.7,
            color=color,
            linestyle='--',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Macro-F1', fontsize=12)
    ax.set_title('Macro-F1 Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    ## Validation metrics only 
    ax = axes[1, 0]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['val_loss']) + 1)
        ax.plot(
            epochs_hist,
            hist['val_loss'],
            label=name,
            linewidth=2,
            color=color,
            linestyle='-',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Val Loss', fontsize=12)
    ax.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['val_accuracy']) + 1)
        ax.plot(
            epochs_hist,
            hist['val_accuracy'],
            label=name,
            linewidth=2,
            color=color,
            linestyle='-',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Val Accuracy', fontsize=12)
    ax.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    ax = axes[1, 2]
    for i, (hist, name, color) in enumerate(zip(histories, policy_names, colors)):
        epochs_hist = range(1, len(hist['val_macro_f1']) + 1)
        ax.plot(
            epochs_hist,
            hist['val_macro_f1'],
            label=name,
            linewidth=2,
            color=color,
            linestyle='-',
        )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Val Macro-F1', fontsize=12)
    ax.set_title('Validation Macro-F1 Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.suptitle('Ablation Study: Policy Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Ablation comparison saved to {save_path}")
    else:
        plt.show()
    
    plt.close()

def load_training_history(history_file):
    """Load training history from JSON file."""
    with open(history_file, 'r') as f:
        return json.load(f)

