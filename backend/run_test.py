import sys
import pandas as pd
import os

# Add the backend directory to sys.path so we can import from analysis.analyzer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from analysis.analyzer import analyze, calculate_quality_score, generate_issues, generate_cleaning_script

def run_test():
    # Load test data
    file_path = os.path.join(os.path.dirname(__file__), 'test_data', 'raw_test_data.csv')
    df = pd.read_csv(file_path)

    # Run analysis
    report = analyze(df)
    score = calculate_quality_score(report)
    issues = generate_issues(report, score)
    
    # Inject score and issues into report for generate_cleaning_script
    report['quality_score'] = score
    report['issues'] = issues

    # Print results
    print(f"Shape: {report['shape']}")
    print(f"Quality Score: {score}")
    print("Issues:")
    for issue in issues:
        print(f"[{issue['severity'].upper()}] {issue['message']}")

    # Generate cleaning script
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    script_path = os.path.join(output_dir, 'cleaned_data_script.py')
    
    generate_cleaning_script(report, script_path)
    
    file_size = os.path.getsize(script_path)
    print(f"\nCleaning script generated at: {script_path}")
    print(f"File size: {file_size} bytes")
    
    print("\n--- Generated Script Contents ---")
    with open(script_path, 'r') as f:
        print(f.read())
    print("---------------------------------")

if __name__ == "__main__":
    run_test()
