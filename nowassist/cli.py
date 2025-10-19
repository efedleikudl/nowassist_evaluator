"""Command-line interface for the evaluator"""

import argparse
import sys

from .evaluation.evaluator import NowAssistEvaluator


def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(description='Now Assist Evaluator - Production Version')
    parser.add_argument('--cases-csv', required=True, help='Path to cases CSV file')
    parser.add_argument('--case-id', required=True, help='Case ID to evaluate')
    parser.add_argument('--generated', required=True, help='Path to generated text file')
    parser.add_argument('--task', required=True, choices=['summary', 'email', 'kb'], help='Task type')
    parser.add_argument('--draft', help='Path to email draft file (optional)')
    parser.add_argument('--config', default='config.json', help='Configuration file')
    parser.add_argument('--output-csv', default='results.csv', help='Output CSV file')
    parser.add_argument('--sn-model-tag', default='Azure ChatGPT', help='ServiceNow model identifier')
    
    args = parser.parse_args()
    
    try:
        # Initialize evaluator
        evaluator = NowAssistEvaluator(args.config)
        
        # Run evaluation
        results = evaluator.evaluate(
            csv_path=args.cases_csv,
            case_id=args.case_id,
            generated_file=args.generated,
            task=args.task,
            draft_file=args.draft,
            sn_model_tag=getattr(args, 'sn_model_tag', 'Azure ChatGPT')
        )
        
        # Save results
        evaluator.save_results(results, args.output_csv)
        print(f"Results saved to {args.output_csv}")
        
        # Save tidy CSVs for charts (flat wide + optional long tiers)
        flat_out  = evaluator.save_results_flat(results, args.output_csv.replace(".csv","_flat.csv"))
        tiers_out = evaluator.save_tiers_long(results, args.output_csv.replace(".csv","_tiers.csv"))
        print(f"Flat CSV written:  {flat_out}")
        print(f"Tiers CSV written: {tiers_out}")
        
        # Display summary
        print(f"\n=== EVALUATION SUMMARY ===")
        print(f"Case ID: {results.get('case_id')}")
        print(f"Task: {results.get('task')}")
        final_cqi = results.get('final_cqi', 'N/A')
        if isinstance(final_cqi, (int, float)):
            print(f"Final CQI: {final_cqi:.4f}")
        else:
            print(f"Final CQI: {final_cqi}")
        print(f"Confidence: {results.get('confidence_level')} ({results.get('evaluation_confidence', 0):.3f})")
        print(f"Reference Grade: {results.get('selected_reference_grade')} ({results.get('selected_reference_column')})")
        
        if results.get('quality_warnings'):
            print(f"Warnings: {', '.join(results['quality_warnings'])}")
        
        if results.get('error'):
            print(f"Error: {results['error']}")
            return 1
            
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())