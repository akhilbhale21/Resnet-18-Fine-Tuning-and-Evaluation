import os
import json
import signal
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from models import ResNet18_ASL
from datasets import get_dataloaders, SEED

def get_device():
    """
    Get the best available device (MPS for M2/M3/M4).
    """
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_metrics(y_true, y_pred):
    """Compute accuracy and macro-F1 score."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    return {'accuracy': accuracy, 'macro_f1': macro_f1}

def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        dict: Dictionary with 'loss' and 'metrics' keys
    """
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for images, labels in tqdm(train_loader, desc='Training', leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        ## Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        ## Backward pass
        loss.backward()
        optimizer.step()
        
        ## Track metrics
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = running_loss / len(train_loader)
    metrics = compute_metrics(all_labels, all_preds)
    
    return {'loss': avg_loss, 'metrics': metrics}

def validate(model, val_loader, criterion, device):
    """
    Validate the model.
    
    Args:
        model: The model to validate
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run on
        
    Returns:
        dict: Dictionary with 'loss' and 'metrics' keys
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validating', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = running_loss / len(val_loader)
    metrics = compute_metrics(all_labels, all_preds)
    
    return {'loss': avg_loss, 'metrics': metrics}

def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        epoch: Current epoch number
        metrics: Dictionary of metrics
        filepath: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'policy': model.policy
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(filepath, model, optimizer=None, device='cuda'):
    """
    Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        device: Device to load on
        
    Returns:
        dict: Checkpoint dictionary
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"Checkpoint loaded from {filepath}")
    return checkpoint

def train_policy(policy, train_loader, val_loader, num_classes=29, 
                 num_epochs=30, learning_rate=0.001, device='cuda',
                 checkpoint_dir='checkpoints', load_from_checkpoint=None):
    """
    Train a model with a specific policy.
    
    Args:
        policy: Policy string ('T-A', 'T-B', 'T-C', 'S-A')
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_classes: Number of classes (29 for ASL)
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        load_from_checkpoint: Optional path to checkpoint to load from (for T-C)
        
    Returns:
        dict: Training history with losses and metrics per epoch
    """
    print(f"\n{'='*60}")
    print(f"Training Policy: {policy}")
    print(f"{'='*60}")
    
    ## Determine if pretrained based on policy
    pretrained = (policy != 'S-A')
    
    ## Create model
    model = ResNet18_ASL(num_classes=num_classes, pretrained=pretrained, policy=policy)
    model = model.to(device)
    
    ## Load checkpoint for T-C from T-B
    start_epoch = 0
    if load_from_checkpoint and os.path.exists(load_from_checkpoint):
        print(f"Loading checkpoint from {load_from_checkpoint}...")
        checkpoint = torch.load(load_from_checkpoint, map_location=device)
        ## Load the weights (they should be compatible since architecture is the same)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        if policy == 'T-C':
            ## For T-C, we want to "ignore" the original epoch and always train
            model.policy = 'T-C'
            model._apply_policy()
            print("Loaded T-B checkpoint and applied T-C policy (start_epoch ignored)")
        else:
            ## epoch stored in the checkpoint so training can resume.
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch']
    
    ## Setup optimizer - use different learning rates for different policies
    if policy in ['T-A', 'T-B', 'T-C']:
        ## Transfer learning: lower learning rate
        lr = learning_rate * 0.1 if policy == 'T-A' else learning_rate
    else:
        ## Training from scratch: higher learning rate
        lr = learning_rate * 10
    
    optimizer = optim.Adam(model.get_trainable_params(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'train_macro_f1': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_macro_f1': [],
        'best_val_f1': 0.0,
        'best_epoch': 0
    }
    
    best_checkpoint_path = os.path.join(checkpoint_dir, f'policy_{policy}_best.pth')
    final_checkpoint_path = os.path.join(checkpoint_dir, f'policy_{policy}_final.pth')
    history_file = os.path.join(checkpoint_dir, f'policy_{policy}_history.json')
    
    ## signal function to save history on interrupt if val f1 is sufficient at an epoch
    def save_history_on_interrupt(signum, frame):
        print(f"\n\n⚠️  Interrupted! Saving history up to epoch {len(history['train_loss'])}...")
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"✓ History saved to {history_file}")
        print(f"✓ Best checkpoint already saved: {best_checkpoint_path}")
        print("Exiting gracefully...")
        exit(0)
    
    ## Register signal handler for Ctrl+C
    signal.signal(signal.SIGINT, save_history_on_interrupt)
    
    print(f"Learning rate: {lr}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    ## Training loop
    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        ## Train
        train_results = train_epoch(model, train_loader, criterion, optimizer, device)
        
        ## Validate
        val_results = validate(model, val_loader, criterion, device)
        
        ## Update history
        history['train_loss'].append(train_results['loss'])
        history['train_accuracy'].append(train_results['metrics']['accuracy'])
        history['train_macro_f1'].append(train_results['metrics']['macro_f1'])
        history['val_loss'].append(val_results['loss'])
        history['val_accuracy'].append(val_results['metrics']['accuracy'])
        history['val_macro_f1'].append(val_results['metrics']['macro_f1'])
        
        ## Print metrics
        print(f"Train Loss: {train_results['loss']:.4f}, "
              f"Train Acc: {train_results['metrics']['accuracy']:.4f}, "
              f"Train F1: {train_results['metrics']['macro_f1']:.4f}")
        print(f"Val Loss: {val_results['loss']:.4f}, "
              f"Val Acc: {val_results['metrics']['accuracy']:.4f}, "
              f"Val F1: {val_results['metrics']['macro_f1']:.4f}")
        
        ## Save best checkpoint
        current_val_f1 = val_results['metrics']['macro_f1']
        if current_val_f1 > history['best_val_f1']:
            history['best_val_f1'] = current_val_f1
            history['best_epoch'] = epoch + 1
            save_checkpoint(model, optimizer, epoch + 1, val_results['metrics'], best_checkpoint_path)
            print(f"✓ New best validation F1: {current_val_f1:.4f}")
        
        ## Save history after each epoch
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
    
    ## Save final checkpoint
    save_checkpoint(model, optimizer, num_epochs, val_results['metrics'], final_checkpoint_path)
    
    print(f"\nTraining completed for {policy}")
    print(f"Best validation F1: {history['best_val_f1']:.4f} at epoch {history['best_epoch']}")
    
    return history

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ASL model with specified policy')
    parser.add_argument('--policy', type=str, choices=['T-A', 'T-B', 'T-C', 'S-A'], 
                       required=True, help='Training policy')
    parser.add_argument('--data_dir', type=str, default='./asl-alphabet',
                       help='Directory containing ASL dataset')
    parser.add_argument('--num_epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--load_from', type=str, default=None,
                       help='Checkpoint to load from (for T-C)')
    parser.add_argument('--device', type=str, default=get_device(),
                       help='Device to train on (mps/cuda/cpu)')
    
    args = parser.parse_args()
    
    ## Load data
    print("Loading data...")
    train_loader, val_loader, classes = get_dataloaders(args.data_dir)
    print(f"Loaded {len(classes)} classes")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    ## Train
    history = train_policy(
        policy=args.policy,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=len(classes),
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        load_from_checkpoint=args.load_from
    )
    
    ## Save training history
    history_file = os.path.join(args.checkpoint_dir, f'policy_{args.policy}_history.json')
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_file}")

