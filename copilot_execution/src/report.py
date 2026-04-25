# report.py

import pandas as pd
from datetime import datetime
import os

def generate_report(eda_summary, modeling_results, output_path='reports/final_report.html'):
    # Create the HTML report structure
    report_content = f"""
    <html>
    <head>
        <title>Final Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; }}
            h1 {{ color: #333; }}
            h2 {{ color: #555; }}
            p {{ font-size: 14px; }}
            .section {{ margin-bottom: 20px; }}
            .figure {{ margin: 10px 0; }}
        </style>
    </head>
    <body>
        <h1>Final Report</h1>
        <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="section">
            <h2>Exploratory Data Analysis Summary</h2>
            <p>{eda_summary}</p>
        </div>
        
        <div class="section">
            <h2>Statistical Modeling Results</h2>
            <p>{modeling_results}</p>
        </div>
    </body>
    </html>
    """

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Write the report to an HTML file
    with open(output_path, 'w') as f:
        f.write(report_content)

    print(f'Report generated and saved to {output_path}')