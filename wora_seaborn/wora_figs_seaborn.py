"""
Wora Figs Seaborn
Interactive plotting dashboard with Seaborn and .oakfig export
"""

import os
import pandas as pd
from config_module import create_default_config
from app import launch_dashboard

def main():
    """Main entry point for the application"""
    try:
        # Try to load sample data
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        df = iris.frame
        
        print("Launching dashboard with Iris dataset...")
    except ImportError:
        # If scikit-learn is not available, create a simple dataframe
        import numpy as np
        x = np.linspace(0, 10, 100)
        y = np.sin(x)
        df = pd.DataFrame({'x': x, 'y': y, 'y2': y*2, 'y3': y**2})
        
        print("Launching dashboard with sample sine wave data...")
    
    # Create default configuration
    config = create_default_config()
    
    # Launch the dashboard
    launch_dashboard(df, config, os.getcwd())

if __name__ == "__main__":
    main()
