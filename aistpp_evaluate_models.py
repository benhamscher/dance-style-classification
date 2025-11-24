#!/usr/bin/env python3
"""
Baseline Model Evaluation Pipeline

This script evaluates sklearn models on engineered features with support for:
- Multiple segment counts (1, 10 segments)
- Feature variants (segmented vs concatenated)
- Feature filtering (experiment with different feature subsets)

Usage:
    python evaluate_models.py --config config.json
    nohup python evaluate_models.py --config config.json > output.log 2>&1 &
"""

import json
import argparse
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
import pickle
from collections import Counter
import sys
from preprocessing import (
    JOINTS, PHI_FEATURES, LIMB_DISTANCE_FEATURES, FEATURE_STATS,
    get_feature_names, filter_features
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

def load_table(path: Path) -> pd.DataFrame:
    """Load data from various file formats."""
    if path is None or not path.exists():
        return pd.DataFrame()
    if path.suffix == '.csv':
        return pd.read_csv(path)
    if path.suffix in ('.parquet', '.pq'):
        return pd.read_parquet(path)
    if path.suffix == '.pkl':
        with path.open('rb') as f:
            obj = pickle.load(f)
        if isinstance(obj, pd.DataFrame):
            return obj
        if isinstance(obj, dict) and 'dataframe' in obj:
            return obj['dataframe']
        if isinstance(obj, np.ndarray):
            return pd.DataFrame(obj)
    raise ValueError(f'Unsupported file format for {path}')


def prepare_Xy_from_df(df: pd.DataFrame):
    """Prepare X, y, and metadata from dataframe."""
    if df.empty:
        return None, None, None
    meta_cols = [c for c in ['style', 'file', 'segment', 'modality'] if c in df.columns]
    meta_df = df[meta_cols].copy() if meta_cols else pd.DataFrame()
    X = df.drop(columns=meta_cols, errors='ignore')
    non_numeric = X.select_dtypes(include=['object']).columns.tolist()
    if non_numeric:
        X = X.drop(columns=non_numeric)
    y = df['style'] if 'style' in df.columns else None
    return X, y, meta_df


def aggregate_clip_predictions(segment_predictions_df: pd.DataFrame, pipeline) -> pd.DataFrame:
    """Aggregate segment-level predictions to full clip predictions."""
    if segment_predictions_df.empty or 'file' not in segment_predictions_df.columns:
        return pd.DataFrame()
    
    clip_results = []
    
    for filename, group in segment_predictions_df.groupby('file'):
        true_label = group['y_true'].iloc[0]
        pred_counts = Counter(group['y_pred'])
        
        if 'y_proba' in group.columns and len(pred_counts) > 0:
            class_confidences = {}
            for pred_class in pred_counts.keys():
                mask = group['y_pred'] == pred_class
                class_confidences[pred_class] = group.loc[mask, 'y_proba'].sum()
            
            max_count = max(pred_counts.values())
            tied_classes = [k for k, v in pred_counts.items() if v == max_count]
            
            if len(tied_classes) > 1:
                final_pred = max(tied_classes, key=lambda c: class_confidences[c])
                confidence = class_confidences[final_pred] / len(group)
            else:
                final_pred = tied_classes[0]
                confidence = class_confidences[final_pred] / len(group)
        else:
            final_pred = pred_counts.most_common(1)[0][0]
            confidence = pred_counts[final_pred] / len(group)
        
        clip_results.append({
            'file': filename,
            'y_true': true_label,
            'y_pred': final_pred,
            'confidence': confidence,
            'n_segments': len(group)
        })
    
    return pd.DataFrame(clip_results)


def resolve_feature_path(modality: str, n_segments: int, fold_dir: Path, split_role: str, is_concat: bool = False) -> Optional[Path]:
    """Resolve file path based on parameters."""
    suffix = '_concat' if is_concat else ''
    candidate = fold_dir / f'features_{split_role}_{modality}_{n_segments}_segments{suffix}.csv'
    return candidate if candidate.exists() else None


def evaluate_on_test_split(pipeline, label_encoder, X_test, y_test, meta_test, is_concat: bool, 
                          estimator_name: str):
    """Evaluate a trained pipeline on test data."""
    is_xgboost = 'XGBoost' in estimator_name or 'XGB' in estimator_name
    
    if is_xgboost and label_encoder is not None:
        y_test_encoded = label_encoder.transform(y_test)
    else:
        y_test_encoded = y_test
    
    y_pred_encoded = pipeline.predict(X_test)
    
    if label_encoder is not None:
        y_pred = label_encoder.inverse_transform(y_pred_encoded)
    else:
        y_pred = y_pred_encoded
    
    # Get prediction probabilities
    try:
        y_proba = pipeline.predict_proba(X_test)
        y_pred_proba = np.array([y_proba[i, pred_idx] for i, pred_idx in enumerate(y_pred_encoded)])
    except:
        y_pred_proba = None
    
    # Evaluation strategy
    if is_concat:
        clip_pred_df = pd.DataFrame({
            'y_true': y_test.values,
            'y_pred': y_pred
        })
        if y_pred_proba is not None:
            clip_pred_df['confidence'] = y_pred_proba
        if 'file' in meta_test.columns:
            clip_pred_df['file'] = meta_test['file'].values
        
        clip_accuracy = float(accuracy_score(y_test, y_pred))
        n_clips = len(y_test)
        mean_confidence = float(y_pred_proba.mean()) if y_pred_proba is not None else None
        
    else:
        segment_pred_df = pd.DataFrame({
            'y_true': y_test.values,
            'y_pred': y_pred,
            'file': meta_test['file'].values
        })
        if y_pred_proba is not None:
            segment_pred_df['y_proba'] = y_pred_proba
        if 'segment' in meta_test.columns:
            segment_pred_df['segment'] = meta_test['segment'].values
        
        clip_pred_df = aggregate_clip_predictions(segment_pred_df, pipeline)
        
        clip_accuracy = float(accuracy_score(clip_pred_df['y_true'], clip_pred_df['y_pred']))
        n_clips = len(clip_pred_df)
        mean_confidence = float(clip_pred_df['confidence'].mean())
    
    return clip_pred_df, clip_accuracy, n_clips, mean_confidence


def run_cross_eval_optimized(estimator_factory, estimator_name: str, modality: str, n_segments: int, 
                             train_split: str, test_splits: list[str], results_dir: Path, n_folds: int,
                             fold_roots: dict, is_concat: bool = False, feature_filter: Optional[dict] = None, 
                             use_scaling: bool = True):
    """
    Run cross-validation with optimized training: train once per train_split, evaluate on multiple test_splits.
    This eliminates redundant training when the same training data is used for multiple test splits.
    """
    # Build feature filter name for subdirectory
    filter_name = 'all_features'
    if feature_filter:
        parts = []
        if feature_filter.get('include_groups'):
            parts.append('_'.join(feature_filter['include_groups']))
        if feature_filter.get('exclude_groups'):
            parts.append('no_' + '_'.join(feature_filter['exclude_groups']))
        if feature_filter.get('exclude_patterns'):
            parts.append('no_' + '_'.join(feature_filter['exclude_patterns']))
        if parts:
            filter_name = '_'.join(parts)
    
    variant = 'concat' if is_concat else 'segmented'
    is_xgboost = 'XGBoost' in estimator_name or 'XGB' in estimator_name
    
    # Store results for all test splits
    all_summaries = {}
    for test_split in test_splits:
        all_summaries[test_split] = {
            'fold_records': [],
            'missing_folds': []
        }
    
    # Train once per fold, evaluate on all test splits
    for fold in range(1, n_folds + 1):
        train_dir = fold_roots[train_split] / f'fold{fold}'
        train_path = resolve_feature_path(modality, n_segments, train_dir, 'train', is_concat)
        
        if train_path is None:
            for test_split in test_splits:
                all_summaries[test_split]['missing_folds'].append(fold)
            print(f'  Fold {fold}: missing train file for {modality} {n_segments}seg {variant} (train={train_split})')
            continue
        
        # Load and prepare training data
        df_train = load_table(train_path)
        if feature_filter:
            df_train = filter_features(df_train, **feature_filter)
        
        X_train, y_train, _ = prepare_Xy_from_df(df_train)
        
        if X_train is None or y_train is None:
            for test_split in test_splits:
                all_summaries[test_split]['missing_folds'].append(fold)
            print(f'  Fold {fold}: empty train data for {modality} {n_segments}seg {variant} (train={train_split})')
            continue
        
        # Handle label encoding for XGBoost
        label_encoder = None
        if is_xgboost:
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
        else:
            y_train_encoded = y_train
        
        # Build and train pipeline ONCE
        if use_scaling:
            pipeline = make_pipeline(SimpleImputer(strategy='mean'), StandardScaler(), estimator_factory())
        else:
            pipeline = make_pipeline(SimpleImputer(strategy='mean'), estimator_factory())
        
        print(f'  Fold {fold}: Training on {train_split} ({len(X_train)} samples)...')
        pipeline.fit(X_train, y_train_encoded)
        
        # Now evaluate on all test splits using this trained model
        for test_split in test_splits:
            test_dir = fold_roots[test_split] / f'fold{fold}'
            test_path = resolve_feature_path(modality, n_segments, test_dir, 'test', is_concat)
            
            if test_path is None:
                all_summaries[test_split]['missing_folds'].append(fold)
                print(f'  Fold {fold}: missing test file for {test_split}')
                continue
            
            # Load and prepare test data
            df_test = load_table(test_path)
            if feature_filter:
                df_test = filter_features(df_test, **feature_filter)
            
            X_test, y_test, meta_test = prepare_Xy_from_df(df_test)
            
            if X_test is None or y_test is None:
                all_summaries[test_split]['missing_folds'].append(fold)
                print(f'  Fold {fold}: empty test data for {test_split}')
                continue
            
            # Evaluate using the trained pipeline
            clip_pred_df, clip_accuracy, n_clips, mean_confidence = evaluate_on_test_split(
                pipeline, label_encoder, X_test, y_test, meta_test, is_concat, estimator_name
            )
            
            # Save results for this test split
            combo_dir = Path(results_dir / estimator_name / modality / f'{n_segments}_segments' / filter_name / f'{train_split}_to_{test_split}')
            fold_dir = combo_dir / f'fold{fold}'
            clip_dir = fold_dir / variant
            clip_dir.mkdir(parents=True, exist_ok=True)
            clip_pred_df.to_csv(clip_dir / 'predictions.csv', index=False)
            
            # Record results for this test split
            clip_summary = {
                'fold': fold,
                'accuracy': clip_accuracy,
                'n_clips': n_clips,
                'mean_confidence': mean_confidence,
                'is_concat': is_concat
            }
            
            (clip_dir / 'summary.json').write_text(json.dumps(clip_summary, indent=2))
            all_summaries[test_split]['fold_records'].append(clip_summary)
            
            print(f'  Fold {fold}: {train_split}->{test_split} clip_acc={clip_accuracy:.4f} ({n_clips} clips)')
    
    # Save overall summaries for each test split and return them
    result_summaries = []
    variant_suffix = 'concat' if is_concat else 'segmented'
    
    for test_split in test_splits:
        fold_records = all_summaries[test_split]['fold_records']
        missing_folds = all_summaries[test_split]['missing_folds']
        
        if fold_records:
            combo_dir = Path(results_dir / estimator_name / modality / f'{n_segments}_segments' / filter_name / f'{train_split}_to_{test_split}')
            combo_dir.mkdir(parents=True, exist_ok=True)
            
            summary_clip = {
                'modality': modality,
                'n_segments': n_segments,
                'is_concat': is_concat,
                'feature_filter': filter_name,
                'train_split': train_split,
                'test_split': test_split,
                'folds_evaluated': [r['fold'] for r in fold_records],
                'missing_folds': missing_folds,
                'mean_accuracy': float(np.mean([r['accuracy'] for r in fold_records])),
                'std_accuracy': float(np.std([r['accuracy'] for r in fold_records])),
                'mean_confidence': float(np.mean([r['mean_confidence'] for r in fold_records if r['mean_confidence'] is not None])),
                'n_folds': len(fold_records)
            }
            (combo_dir / f'full_clip_eval_summary_{variant_suffix}.json').write_text(json.dumps(summary_clip, indent=2))
            result_summaries.append(summary_clip)
    
    return result_summaries


def evaluate_estimator(estimator_factory, estimator_name: str, config: dict, 
                      feature_filters: list = None, use_scaling: bool = True, modality: str = None):
    """Evaluate estimator across all configurations with optimized training."""
    segment_counts = config['segment_counts']
    feature_variants = config['feature_variants']
    modalities = config['modalities']
    combinations = [(t['train'], t['test']) for t in config['train_test_combinations']]
    results_root = Path(config['results_dir'])
    n_folds = config['n_folds']
    fold_roots = {k: Path(v).expanduser() for k, v in config['fold_roots'].items()}
    
    feature_filters = feature_filters or [None]
    
    all_summaries = []
    
    # Group combinations by train_split to eliminate redundant training
    train_to_tests = {}
    for train_split, test_split in combinations:
        if train_split not in train_to_tests:
            train_to_tests[train_split] = []
        train_to_tests[train_split].append(test_split)
    
    for n_segments in segment_counts:
        for variant in feature_variants:
            is_concat = (variant == 'concat')
            if not is_concat and n_segments == 1:
                continue  # Skip invalid combination
            for mod in ([modality] if modality else modalities):
                for feature_filter in feature_filters:
                    filter_desc = 'all' if feature_filter is None else str(feature_filter.get('include_groups', 'filtered'))
                    
                    # Process each unique training split once
                    for train_split, test_splits in train_to_tests.items():
                        test_splits_str = ', '.join(test_splits)
                        print(f'Running {estimator_name}: {n_segments}seg {variant} / {mod} / {filter_desc}')
                        print(f'  Training on {train_split}, evaluating on: {test_splits_str}')
                        
                        summaries = run_cross_eval_optimized(
                            estimator_factory, estimator_name, mod, n_segments,
                            train_split, test_splits, results_root, n_folds, fold_roots,
                            is_concat=is_concat, feature_filter=feature_filter, use_scaling=use_scaling
                        )
                        if summaries:
                            all_summaries.extend(summaries)
    
    # Save consolidated summary
    if all_summaries:
        results_sub = (results_root / estimator_name)
        results_sub.mkdir(parents=True, exist_ok=True)
        summary_df = pd.DataFrame(all_summaries)
        summary_df.to_csv(results_sub / f'{estimator_name}_clip_summary.csv', index=False)
        return summary_df
    else:
        return pd.DataFrame()


def run_ablation_experiments(models: dict, config: dict):
    """Run feature ablation experiments with systematic feature group configurations."""
    
    # Define feature configurations
    feature_configs_3d = config.get('feature_configs_3d', [
        ('all_with_fft', None, None, None),
        ('all_no_fft', None, None, ['_fft']),
        # ('no_phi_with_fft', None, ['phi'], None),
        # ('no_phi_no_fft', None, ['phi'], ['_fft']),
    ])

    feature_configs_2d = config.get('feature_configs_2d', [
        ('all_with_fft', None, ['phi'], None),
        ('all_no_fft', None, ['phi'], ['_fft']),
    ])

    def build_filter_config(include_groups, exclude_groups, exclude_patterns):
        """Build filter dict from parameters."""
        config_dict = {}
        if include_groups:
            config_dict['include_groups'] = include_groups
        if exclude_groups:
            config_dict['exclude_groups'] = exclude_groups
        if exclude_patterns:
            config_dict['exclude_patterns'] = exclude_patterns
        return config_dict if config_dict else None

    all_results = {}

    for model_name, (factory, use_scaling) in models.items():
        print(f"\n{'='*80}")
        print(f"Running experiments for {model_name}")
        print(f"{'='*80}\n")
        
        for modality in config['modalities']:
            if modality == '3d':
                configs = feature_configs_3d
            else:
                configs = feature_configs_2d
            
            for config_name, include_groups, exclude_groups, exclude_patterns in configs:
                filter_config = build_filter_config(include_groups, exclude_groups, exclude_patterns)
                exp_name = f"{model_name}_{modality}_{config_name}"
                
                print(f"\n--- {exp_name} ---")
                print(f"Filter: include={include_groups}, exclude_groups={exclude_groups}, exclude_patterns={exclude_patterns}")
                
                result_df = evaluate_estimator(
                    factory,
                    estimator_name=f"{model_name}_{config_name}",
                    config=config,
                    feature_filters=[filter_config],
                    use_scaling=use_scaling,
                    modality=modality
                )
                
                all_results[exp_name] = result_df
                
                if not result_df.empty:
                    mean_acc = result_df['mean_accuracy'].mean()
                    print(f"✓ Completed: Average accuracy = {mean_acc:.4f}")
                        
    return all_results


def summarize_ablation_results(results: dict, output_path: Path = None):
    """Create a comprehensive summary of ablation experiment results."""
    summary_rows = []
    
    for exp_name, df in results.items():
        if df.empty:
            continue
        
        parts = exp_name.split('_')
        model_name = parts[0]
        modality = parts[1]
        config_name = '_'.join(parts[2:])
        
        for (train_split, test_split), group in df.groupby(['train_split', 'test_split']):
            for n_segments, seg_group in group.groupby('n_segments'):
                for is_concat, variant_group in seg_group.groupby('is_concat'):
                    summary_rows.append({
                        'model': model_name,
                        'modality': modality,
                        'config': config_name,
                        'n_segments': n_segments,
                        'is_concat': is_concat,
                        'train_split': train_split,
                        'test_split': test_split,
                        'mean_accuracy': variant_group['mean_accuracy'].mean(),
                        'std_accuracy': variant_group['std_accuracy'].mean(),
                        'mean_confidence': variant_group['mean_confidence'].mean(),
                        'n_folds': variant_group['n_folds'].sum()
                    })
    
    summary_df = pd.DataFrame(summary_rows)
    
    if output_path and not summary_df.empty:
        summary_df.to_csv(output_path, index=False)
        print(f"\n✅ Summary saved to: {output_path}")
    
    return summary_df


# ============================================================================
# MODEL FACTORIES
# ============================================================================

def get_model_factory(model_name: str, model_params: dict):
    """Get model factory function and scaling flag."""
    if model_name == 'RandomForest':
        return (
            lambda: RandomForestClassifier(**model_params),
            False
        )
    elif model_name == 'LogisticRegression':
        return (
            lambda: LogisticRegression(**model_params),
            True
        )
    elif model_name == 'XGBoost':
        return (
            lambda: XGBClassifier(**model_params),
            False
        )
    elif model_name == 'MLP':
        return (
            lambda: MLPClassifier(**model_params),
            True
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def load_config(config_path: str) -> dict:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Run baseline model evaluation experiments')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration JSON file')
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Build models dictionary
    models = {}
    for model_name, model_config in config['models'].items():
        factory, use_scaling = get_model_factory(model_name, model_config['params'])
        models[model_name] = (factory, use_scaling)
    
    # Print experiment configuration
    print("\n" + "="*80)
    print("EXPERIMENT CONFIGURATION")
    print("="*80)
    print(f"Models: {list(models.keys())}")
    print(f"Modalities: {config['modalities']}")
    print(f"Segment counts: {config['segment_counts']}")
    print(f"Feature variants: {config['feature_variants']}")
    print(f"N folds: {config['n_folds']}")
    print(f"Results directory: {config['results_dir']}")
    print("="*80 + "\n")
    
    # Run ablation experiments
    print("Starting comprehensive feature ablation experiments...")
    ablation_results = run_ablation_experiments(models, config)
    
    print(f"\n{'='*80}")
    print(f"All experiments completed!")
    print(f"Total experiments run: {len([r for r in ablation_results.values() if not r.empty])}")
    print(f"{'='*80}")
    
    # Create summary
    results_dir = Path(config['results_dir'])
    summary_df = summarize_ablation_results(
        ablation_results,
        output_path=results_dir / 'ablation_study_summary.csv'
    )
    
    print(f"\nResults saved to: {results_dir}")
    print("\nDone!")


if __name__ == '__main__':
    main()
