#!/usr/bin/env python3
"""
Model evaluation script

This script provides easy access to various model evaluation and analysis tools.
"""

import sys
import os
import argparse

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_qat_comparison():
    """Run QAT vs Normal model comparison"""
    from analysis.model_comparison.normal_vs_qat import compare_models
    print("Running QAT vs Normal model comparison...")
    compare_models()

def run_perplexity_analysis():
    """Run perplexity vs context length analysis"""
    from analysis.model_comparison.perplexity_analysis import main as ppl_main
    print("Running perplexity vs context length analysis...")
    ppl_main()

def run_model_scaling_analysis():
    """Run model scaling analysis"""
    from analysis.model_scaling.size_analysis import main as scaling_main
    print("Running model scaling analysis...")
    scaling_main()

def run_optimization_analysis():
    """Run optimization strategy analysis"""
    from analysis.optimization_analysis.optimization_study import main as opt_main
    print("Running optimization strategy analysis...")
    opt_main()

def main():
    parser = argparse.ArgumentParser(description='Evaluate and analyze trained models')
    parser.add_argument('analysis_type', choices=[
        'qat_comparison', 'perplexity', 'scaling', 'optimization', 'all'
    ], help='Type of analysis to run')
    
    args = parser.parse_args()
    
    if args.analysis_type == 'qat_comparison':
        run_qat_comparison()
    elif args.analysis_type == 'perplexity':
        run_perplexity_analysis()
    elif args.analysis_type == 'scaling':
        run_model_scaling_analysis()
    elif args.analysis_type == 'optimization':
        run_optimization_analysis()
    elif args.analysis_type == 'all':
        print("Running all analyses...")
        run_qat_comparison()
        run_perplexity_analysis()
        run_model_scaling_analysis()
        run_optimization_analysis()

if __name__ == "__main__":
    main()

