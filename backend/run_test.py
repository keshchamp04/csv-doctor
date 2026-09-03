import sys
import pandas as pd
import os

# Add the backend directory to sys.path so we can import from analysis.analyzer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from analysis.analyzer import analyze, calculate_quality_score, generate_issues

def run_test():
    # Load test data
    file_path = os.path.join(os.path.dirname(__file__), 'test_data', 'raw_test_data.csv')
    df = pd.read_csv(file_path)

    # Run analysis
    report = analyze(df)
    score = calculate_quality_score(report)
    issues = generate_issues(report, score)

    # Print results
    print(f"Shape: {report['shape']}")
    print(f"Quality Score: {score}")
    print("Issues:")
    for issue in issues:
        print(f"[{issue['severity'].upper()}] {issue['message']}")

if __name__ == "__main__":
    run_test()
