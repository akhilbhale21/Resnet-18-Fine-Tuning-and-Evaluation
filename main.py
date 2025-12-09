import os
import json
import argparse
from train import train_policy, get_dataloaders
from evaluate import evaluate_model, compare_models, get_device
from utils import plot_training_curves, plot_ablation_comparison, load_training_history

def run_full_experiment(data_dir='./asl-alphabet', 
                       num_epochs=30,
                       checkpoint_dir='checkpoints',
                       results_dir='results',
                       skip_training=False):
    """
    Run the complete Phase 1 experiment.
    
    Args:
        data_dir: Directory containing ASL dataset
        num_epochs: Number of training epochs
        checkpoint_dir: Directory to save checkpoints
        results_dir: Directory to save results
        skip_training: If True, skip training and only evaluate/plot
    """
    print("=" * 80)
    print("Phase 1: ASL Alphabet Classification - Full Experiment")
    print("=" * 80)
    
    ## Create directories
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'training_curves'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'confusion_matrices'), exist_ok=True)
    
    ## Load data once
    print("\n" + "=" * 80)
    print("Loading Data")
    print("=" * 80)
    train_loader, val_loader, classes = get_dataloaders(data_dir)
    num_classes = len(classes)
    print(f"Loaded {num_classes} classes")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    device = get_device()
    print(f"Using device: {device}")
    
    policies = ['T-A', 'T-B', 'S-A']
    histories = {}
    
    ## Step 1: Train T-A, T-B, S-A
    if not skip_training:
        print("\n" + "=" * 80)
        print("Step 1: Training Policies T-A, T-B, S-A")
        print("=" * 80)
        
        for policy in policies:
            print(f"\n{'='*80}")
            print(f"Training {policy}")
            print(f"{'='*80}")
            
            history = train_policy(
                policy=policy,
                train_loader=train_loader,
                val_loader=val_loader,
                num_classes=num_classes,
                num_epochs=num_epochs,
                device=device,
                checkpoint_dir=checkpoint_dir
            )
            histories[policy] = history
            
            ## Save history
            history_file = os.path.join(checkpoint_dir, f'policy_{policy}_history.json')
            with open(history_file, 'w') as f:
                json.dump(history, f, indent=2)
            print(f"Training history saved to {history_file}")
        
        ## Step 2: Train T-C from T-B checkpoint
        print("\n" + "=" * 80)
        print("Step 2: Training Policy T-C (from T-B checkpoint)")
        print("=" * 80)
        
        t_b_checkpoint = os.path.join(checkpoint_dir, 'policy_T-B_best.pth')
        if not os.path.exists(t_b_checkpoint):
            raise FileNotFoundError(f"T-B checkpoint not found: {t_b_checkpoint}")
        
        history = train_policy(
            policy='T-C',
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            num_epochs=num_epochs,
            device=device,
            checkpoint_dir=checkpoint_dir,
            load_from_checkpoint=t_b_checkpoint
        )
        histories['T-C'] = history
        
        ## Save T-C history
        history_file = os.path.join(checkpoint_dir, 'policy_T-C_history.json')
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"Training history saved to {history_file}")
    else:
        print("\n" + "=" * 80)
        print("Skipping Training - Loading Existing Histories")
        print("=" * 80)
        ## Load existing histories
        for policy in ['T-A', 'T-B', 'T-C', 'S-A']:
            history_file = os.path.join(checkpoint_dir, f'policy_{policy}_history.json')
            if os.path.exists(history_file):
                histories[policy] = load_training_history(history_file)
                print(f"Loaded history for {policy}")
    
    ## Step 3: Generate training curves for each policy
    print("\n" + "=" * 80)
    print("Step 3: Generating Training Curves")
    print("=" * 80)
    
    for policy in ['T-A', 'T-B', 'T-C', 'S-A']:
        if policy in histories:
            history_file = os.path.join(checkpoint_dir, f'policy_{policy}_history.json')
            if os.path.exists(history_file):
                history = load_training_history(history_file)
                curve_path = os.path.join(results_dir, 'training_curves', 
                                        f'training_curves_{policy}.png')
                plot_training_curves(history, save_path=curve_path, 
                                   title=f'Training Curves - Policy {policy}')
    
    ## Step 4: Generate ablation comparison plot
    print("\n" + "=" * 80)
    print("Step 4: Generating Ablation Comparison Plot")
    print("=" * 80)
    
    history_files = []
    policy_names = []
    for policy in ['T-A', 'T-B', 'T-C', 'S-A']:
        history_file = os.path.join(checkpoint_dir, f'policy_{policy}_history.json')
        if os.path.exists(history_file):
            history_files.append(history_file)
            policy_names.append(policy)
    
    if len(history_files) == 4:
        ablation_path = os.path.join(results_dir, 'training_curves', 
                                    'ablation_comparison.png')
        plot_ablation_comparison(history_files, policy_names, save_path=ablation_path)
    else:
        print(f"Warning: Only found {len(history_files)} history files, skipping ablation plot")
    
    ## Step 5: Evaluate all models on validation set
    print("\n" + "=" * 80)
    print("Step 5: Evaluating All Models on Validation Set")
    print("=" * 80)
    
    ## Create mapping of policy to checkpoint
    policy_checkpoints = {}
    checkpoint_paths = []
    for policy in ['T-A', 'T-B', 'T-C', 'S-A']:
        checkpoint = os.path.join(checkpoint_dir, f'policy_{policy}_best.pth')
        if os.path.exists(checkpoint):
            policy_checkpoints[policy] = checkpoint
            checkpoint_paths.append(checkpoint)
        else:
            print(f"Warning: Checkpoint not found for {policy}: {checkpoint}")
    
    if checkpoint_paths:
        ## Compare all models (pass as dict to preserve policy names)
        comparison_results = compare_models(
            checkpoint_paths=policy_checkpoints,
            data_dir=data_dir,
            dataset_type='val',
            num_classes=num_classes,
            device=device,
            save_dir=results_dir
        )
        
        ## Select best model (by macro-F1)
        best_policy = max(comparison_results.items(), key=lambda x: x[1]['macro_f1'])
        best_policy_name = best_policy[0]
        best_checkpoint = policy_checkpoints.get(best_policy_name)
        
        if best_checkpoint is None:
            ## Fallback: use the first checkpoint path
            best_checkpoint = checkpoint_paths[0]
            best_policy_name = list(policy_checkpoints.keys())[0]
        
        print("\n" + "=" * 80)
        print(f"Best Model Selected: {best_policy_name}")
        print(f"Validation Macro-F1: {best_policy[1]['macro_f1']:.4f}")
        print(f"Checkpoint: {best_checkpoint}")
        print("=" * 80)
        
        ## Save best model info
        best_model_info = {
            'best_policy': best_policy_name,
            'best_checkpoint': best_checkpoint,
            'validation_macro_f1': best_policy[1]['macro_f1'],
            'validation_accuracy': best_policy[1]['accuracy'],
            'all_results': comparison_results
        }
        best_model_file = os.path.join(results_dir, 'best_model.json')
        with open(best_model_file, 'w') as f:
            json.dump(best_model_info, f, indent=2)
        print(f"Best model info saved to {best_model_file}")
        
        # Step 6: Evaluate best model on original test set (exactly once)
        print("\n" + "=" * 80)
        print("Step 6: Evaluating Best Model on Original Test Set")
        print("=" * 80)
        print("(This is the single evaluation on the held-out test set)")
        
        test_results = evaluate_model(
            checkpoint_path=best_checkpoint,
            data_dir=data_dir,
            dataset_type='test',
            num_classes=num_classes,
            device=device,
            save_dir=results_dir
        )
        
        print("\n" + "=" * 80)
        print("Test Set Results (Original 28 images)")
        print("=" * 80)
        print(f"Accuracy: {test_results['accuracy']:.4f} ({test_results['accuracy']*100:.2f}%)")
        print(f"Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"Loss: {test_results['loss']:.4f}")
        
        ## Save test results
        test_results_file = os.path.join(results_dir, 'test_results.json')
        with open(test_results_file, 'w') as f:
            json.dump({
                'checkpoint': best_checkpoint,
                'policy': best_policy_name,
                'accuracy': test_results['accuracy'],
                'macro_f1': test_results['macro_f1'],
                'loss': test_results['loss']
            }, f, indent=2)
        print(f"Test results saved to {test_results_file}")
        
        print("\n" + "=" * 80)
        print("Experiment Complete!")
        print("=" * 80)
        print(f"\nSummary:")
        print(f"  Best Model: {best_policy_name}")
        print(f"  Validation Macro-F1: {best_policy[1]['macro_f1']:.4f}")
        print(f"  Test Accuracy: {test_results['accuracy']:.4f}")
        print(f"  Test Macro-F1: {test_results['macro_f1']:.4f}")
        print(f"\nResults saved to: {results_dir}")
        print(f"Checkpoints saved to: {checkpoint_dir}")
        print("\nTo evaluate on custom test set later, run:")
        print(f"  python evaluate.py --checkpoint {best_checkpoint} --dataset_type custom --custom_test_dir ./new_test_set")
    else:
        print("Error: No checkpoints found for evaluation")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run full Phase 1 experiment')
    parser.add_argument('--data_dir', type=str, default='./asl-alphabet',
                       help='Directory containing ASL dataset')
    parser.add_argument('--num_epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory to save/load checkpoints')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip training and only evaluate/plot (use existing checkpoints)')
    
    args = parser.parse_args()
    
    run_full_experiment(
        data_dir=args.data_dir,
        num_epochs=args.num_epochs,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        skip_training=args.skip_training
    )

