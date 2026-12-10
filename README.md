## Ghost of Eden Park: Evaluating Venue Advantage in Test Rugby

**Course:** DSC 599 - Senior Data Science Capstone

**Application Link:** [Rugby Match Simulator](https://ghostofedenpark-572nqms5bamwxcuedilcqc.streamlit.app)

![Application screenshot](screenshot.png)



## Project Overview

July 3rd, 1994 was the last time the New Zealand All Blacks lost at Eden Park. Since then, they haven't lost a test in 54 tries. However, 
why can't the All Blacks replicate this success in other venues in New Zealand? How much does home advantage matter in the very small
margin game of test rugby? This project seeks to quantify that advantage through a model that quantifies the effect of the venue
on the match along with what occurred during the match. Through this model, we can identify which venues give the home nation an added boost
when it comes to match performance and outcome beyond traditional wins and losses. 

## Repository Overview

## 1. Data `/data`

Consists of datasets collected from the rugbypy database
- `aggregated_stats.xlsx` - Match stats collected using the rugbypy.player package
- `data_dictionary.xlsx` - description of variables
- `detailed_test_matches.xlsx` - Description of test match contexts and the final score of each match
- `test_nations.xlsx` - List of all Tier 1 Test Nations according to World Rugby
- `team_stats.xlsx` - Match stats collected using the rugbypy.team package

## 2. Analysis Notebooks

- `analysis.ipynb` - Where the data cleaning, model testing, and model validation take place
- `eda.ipynb` - Produced basic bar charts
- `data_collection.ipynb` - Collecting data through the rugbypy package and converting to Excel files
- `player_data.ipynb` - Collecting match data through the rugbypy.player package
- `requirements.txt` - list of required packages for `analysis.ipynb`

## 3. Tables and Plots `/tables_and_plots`

- `calibration.png` - a calibration plot that compares model predictions to its observed values
- `gam_glmm_fold_comp.png` - table that compares each model's performance in each fold using accuracy, log loss, and AUC
- `gam_summary.png` - shows the significance as well as the linear/non-linear terms in the model
- `missing_data.png` - a screenshot showing the amount of missing data in the dataset; used in presentation
- `residual_diagnostics.png` - a qq-plot, residual v. fitted plot, and a residuals histogram to validate model performance
- `smooth_terms.png` - showing the partial effect of each non-linear term in the model
- `venue_advantage_zoom.png` - shows the most impactful venues and their confidence intervals
- `venue_count.png` - a bar chart that shows the number of test matches hosted at each venue in the dataset
- `win_counts.png` - a bar chart that shows the number of times the home team won their test match

## 4. Application Development `/app`

- `app.py` - serves as the streamlit interface. Loads the bundle, filters the venues, and describes each result
- `match_sim.py` - description of every function, including how the swing is calculated, and the table of every value that `simulate_match()` returns
- `sim_bundle.joblib` - what each key holds
- `requirements.txt` - contains app-only dependencies to run on Streamlit Community Cloud

## Repository Structure
```
├── app/
│   ├── app.py                  
│   ├── match_sim.py            
│   ├── sim_bundle.joblib       
│   └── requirements.txt        
├── data/
│   ├── aggregated_stats.xlsx   
│   ├── data_dictionary.xlsx    
│   ├── detailed_test_matches.xlsx  
│   ├── team_stats.xlsx         
│   └── test_nations.xlsx       
├── tables_and_plots/
│   ├── gam_summary.png         
│   ├── missing_data.png        
│   ├── model_comparison.png    
│   ├── smooth_terms.png        
│   ├── venue_advantage_zoom.png  
│   ├── venue_count.png         
│   └── win_counts.png          
├── data_collection.ipynb       
├── player_data.ipynb           
├── eda.ipynb                   
├── analysis.ipynb              
├── requirements.txt
|-- eden_park_writeup.pdf ## contains paper           
└── README.md


```



