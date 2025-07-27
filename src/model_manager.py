#!/usr/bin/env python3
"""
DQN Model Management Utility
Helps manage DQN models with listing, selection, and cleanup functionality.
"""

import os
import glob
import re
import argparse
import shutil
from datetime import datetime
from src.algorithm.dqn.DQN_pytorch_gpu import DQN

def list_models(model_path):
    """List all available models"""
    print(f"\n[INFO] Searching for models in: {model_path}")
    
    # Create a temporary DQN instance just to use the list_available_models method
    temp_agent = DQN(192, 176, 5, model_path, "temp_logs", specific_model="dummy")
    models = temp_agent.list_available_models()
    temp_agent.close_writer()
    
    if not models:
        print("  No models found.")
        return []
    
    print(f"\n[INFO] Found {len(models)} models:")
    print("  ID  | Episode | Session (Timestamp)        | Path")
    print("  " + "-" * 80)
    
    for i, model in enumerate(models):
        session_time = model['session']
        try:
            # Parse timestamp for better display
            dt = datetime.strptime(session_time, "%Y%m%d_%H%M%S")
            formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
        except:
            formatted_time = session_time
        
        print(f"  {i+1:2d}  | {model['episode']:7d} | {formatted_time:25s} | {model['path']}")
    
    return models

def select_model(models, model_id):
    """Select a model by ID"""
    if not models:
        print("[ERROR] No models available")
        return None
    
    try:
        model_idx = int(model_id) - 1
        if 0 <= model_idx < len(models):
            selected = models[model_idx]
            print(f"[INFO] Selected model: Episode {selected['episode']} from session {selected['session']}")
            print(f"[INFO] Path: {selected['path']}")
            return selected['path']
        else:
            print(f"[ERROR] Invalid model ID. Please choose between 1 and {len(models)}")
            return None
    except ValueError:
        print("[ERROR] Invalid model ID. Please enter a number.")
        return None

def cleanup_old_sessions(model_path, keep_sessions=5):
    """Remove old model sessions, keeping only the most recent ones"""
    session_dirs = []
    
    # Find all session directories
    for item in os.listdir(model_path):
        full_path = os.path.join(model_path, item)
        if os.path.isdir(full_path) and re.match(r'\d{8}_\d{6}', item):
            session_dirs.append((item, full_path))
    
    if len(session_dirs) <= keep_sessions:
        print(f"[INFO] Found {len(session_dirs)} sessions, keeping all (limit: {keep_sessions})")
        return
    
    # Sort by timestamp (newest first)
    session_dirs.sort(reverse=True)
    
    # Keep the most recent sessions, remove the rest
    sessions_to_keep = session_dirs[:keep_sessions]
    sessions_to_remove = session_dirs[keep_sessions:]
    
    print(f"[INFO] Found {len(session_dirs)} sessions")
    print(f"[INFO] Keeping {len(sessions_to_keep)} most recent sessions:")
    for session, _ in sessions_to_keep:
        print(f"  - {session}")
    
    print(f"[INFO] Removing {len(sessions_to_remove)} old sessions:")
    for session, path in sessions_to_remove:
        print(f"  - {session}")
        try:
            shutil.rmtree(path)
            print(f"    ✓ Removed: {path}")
        except Exception as e:
            print(f"    ✗ Failed to remove {path}: {e}")

def main():
    parser = argparse.ArgumentParser(description='DQN Model Manager')
    parser.add_argument('--model-path', type=str, default='model_pytorch',
                        help='Base path for model storage (default: model_pytorch)')
    parser.add_argument('--list', action='store_true',
                        help='List all available models')
    parser.add_argument('--select', type=str, metavar='ID',
                        help='Select a model by ID (use with --list first)')
    parser.add_argument('--cleanup', action='store_true',
                        help='Clean up old model sessions')
    parser.add_argument('--keep-sessions', type=int, default=5,
                        help='Number of recent sessions to keep during cleanup (default: 5)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        print(f"[ERROR] Model path does not exist: {args.model_path}")
        return
    
    if args.cleanup:
        print(f"[INFO] Cleaning up old sessions (keeping {args.keep_sessions} most recent)")
        cleanup_old_sessions(args.model_path, args.keep_sessions)
        print("[INFO] Cleanup completed")
    
    if args.list or args.select:
        models = list_models(args.model_path)
        
        if args.select:
            selected_path = select_model(models, args.select)
            if selected_path:
                print(f"\n[INFO] To use this model in training:")
                print(f"  python DQN_sekiro_training_pytorch.py --model '{selected_path}'")
                print(f"\n[INFO] To use this model in testing:")
                print(f"  python DQN_sekiro_testing_pytorch.py --model '{selected_path}'")
    
    if not any([args.list, args.select, args.cleanup]):
        parser.print_help()

if __name__ == '__main__':
    main() 