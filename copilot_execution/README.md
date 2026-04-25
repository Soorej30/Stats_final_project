# Project Title: Statistical Analysis of Combined Data by Year

## Overview
This project aims to perform a comprehensive statistical analysis on a dataset structured by year, containing various features relevant to a specific business problem. The analysis will include exploratory data analysis (EDA), statistical modeling, and the generation of a final report.

## Project Structure
The project is organized into several directories and files, each serving a specific purpose:

- **data/**: Contains both cleaned and raw data files.
  - **cleaned_data/**: 
    - `combined_data_by_year.csv`: The main dataset used for analysis.
    - `field_descriptions.csv`: Descriptions of the columns in the combined dataset.
  - **raw_data/**: Intended for storing any raw data files.

- **notebooks/**: Contains Jupyter notebooks for different stages of the analysis.
  - `01_eda.ipynb`: Exploratory data analysis notebook.
  - `02_statistical_modeling.ipynb`: Statistical modeling notebook.
  - `03_report_generation.ipynb`: Report generation notebook.

- **src/**: Contains Python scripts for various functionalities.
  - `data_processing.py`: Functions for loading and cleaning the dataset.
  - `eda.py`: Functions for exploratory data analysis.
  - `modeling.py`: Functions for applying statistical models.
  - `report.py`: Functions for generating the final report.
  - `utils.py`: Utility functions for common tasks.

- **reports/**: Contains output files from the analysis.
  - **figures/**: Folder for storing figures generated during the analysis.
  - `final_report.html`: The final polished report generated from the analysis.

- **tests/**: Contains unit tests for the project.
  - `test_data_processing.py`: Unit tests for data processing functions.

- **requirements.txt**: Lists the Python packages required for the project.

- **environment.yml**: Defines the environment configuration for setting up a conda environment.

- **.gitignore**: Specifies files and directories to be ignored by version control.

## Setup Instructions
1. Clone the repository to your local machine.
2. Navigate to the project directory.
3. Set up the environment using the provided `environment.yml` file:
   ```
   conda env create -f environment.yml
   ```
4. Activate the environment:
   ```
   conda activate <environment_name>
   ```
5. Install any additional requirements listed in `requirements.txt`:
   ```
   pip install -r requirements.txt
   ```

## Usage Guidelines
- Use the Jupyter notebooks in the `notebooks/` directory to perform EDA, statistical modeling, and report generation.
- Refer to the scripts in the `src/` directory for reusable functions and utilities.
- Ensure to run the tests in the `tests/` directory to validate the functionality of the data processing scripts.

## Conclusion
This project provides a structured approach to analyzing a dataset through statistical methods, ensuring that results are well-documented and reproducible.