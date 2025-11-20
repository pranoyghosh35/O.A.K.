"""
Main Application Module for Wora Seaborn
Combines all modules and launches the dashboard
"""

import os
import json
import dash
import dash_bootstrap_components as dbc
from dash import dcc, html

from config_module import create_default_config
from ui_components import create_app_layout, create_custom_css
from controller import register_callbacks

def launch_dashboard(df, config=None, output_dir=None, port=8050):
    """Launch interactive dashboard for creating plots with seaborn"""
    # Use provided config or create default
    if config is None:
        config = create_default_config()
    
    # Use provided output dir or current directory
    if output_dir is None:
        output_dir = os.getcwd()
    
    # Initialize Dash app
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    
    # Add custom CSS
    app.index_string = f'''
    <!DOCTYPE html>
    <html>
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Wora_Seaborn</title>
            {{%css%}}
            <style>
                {create_custom_css()}
            </style>
        </head>
        <body>
            {{%app_entry%}}
            <footer>
                {{%config%}}
                {{%scripts%}}
                {{%renderer%}}
            </footer>
        </body>
    </html>
    '''
    
    # Create app layout
    app.layout = create_app_layout(config, df.columns)
    
    # Register callbacks
    register_callbacks(app, df, output_dir)
    
    # Run the server
    app.run(debug=True, port=port)
    
    return app

if __name__ == '__main__':
    # Demo: Load sample data for testing
    import pandas as pd
    from sklearn.datasets import load_iris
    
    iris = load_iris(as_frame=True)
    df = iris.frame
    
    # Launch dashboard with sample data
    launch_dashboard(df)
