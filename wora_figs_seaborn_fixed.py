import os
import json
import zipfile
import traceback
import base64
import copy  # Added for deep copying of configs
from datetime import datetime
import io  # Explicitly import io

import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import dash
from dash import dcc, html, Input, Output, State, ALL, ctx, MATCH
# Import dash bootstrap components if available, otherwise define a fallback
try:
    import dash_bootstrap_components as dbc
    has_dbc = True
except ImportError:
    has_dbc = False
    print("dash_bootstrap_components not found, using standard components")

# --- Defaults & choices ---
CSS_COLORS = [
    'red','blue','green','orange','purple','black','gray','yellow','brown','pink','cyan','magenta'
]
# Light pastel background colors for subplot panels
SUBPLOT_BG_COLORS = [
    '#ffe6e6',  # Light pink
    '#e6f2ff',  # Light blue
    '#e6ffe6',  # Light green
    '#fff2e6',  # Light orange
    '#f2e6ff',  # Light purple
    '#e6e6e6',  # Light gray
    '#fffae6',  # Light yellow
    '#f2e6e6',  # Light brown
    '#ffe6f2',  # Light rose
    '#e6ffff',  # Light cyan
    '#ffe6ff',  # Light magenta
]
PLOT_TYPES = [
    {'label': 'Scatter Plot', 'value': 'scatter', 'mode': 'scatter', 'kind': None},
    {'label': 'Line Plot', 'value': 'line', 'mode': 'line', 'kind': None},
    {'label': 'Scatter + Line', 'value': 'scatter+line', 'mode': 'scatter+line', 'kind': None},
    {'label': 'Bar Chart', 'value': 'bar', 'mode': 'scatter', 'kind': 'bar'},
    {'label': 'Histogram', 'value': 'hist', 'mode': 'scatter', 'kind': 'hist'},
    {'label': 'Density Plot (KDE)', 'value': 'kde', 'mode': 'line', 'kind': 'kde'},
    {'label': 'Box Plot', 'value': 'box', 'mode': 'scatter', 'kind': 'box'},
    {'label': 'Violin Plot', 'value': 'violin', 'mode': 'scatter', 'kind': 'violin'},
    {'label': 'Heatmap (Pivot)', 'value': 'heatmap', 'mode': 'scatter', 'kind': 'heatmap'},
    {'label': 'Pearson Correlation Heatmap', 'value': 'corr_pearson', 'mode': 'scatter', 'kind': 'corr_pearson'},
    {'label': 'Spearman Correlation Heatmap', 'value': 'corr_spearman', 'mode': 'scatter', 'kind': 'corr_spearman'},
]

TRANSFORMS = [
    {'label': 'Log Transform', 'value': 'log'},
    {'label': 'Square Root', 'value': 'sqrt'},
    {'label': 'Square', 'value': 'square'},
    {'label': 'Inverse (1/x)', 'value': 'inverse'},
    {'label': 'Z-Score Standardization', 'value': 'zscore'},
    {'label': 'Min-Max Scaling (0-1)', 'value': 'minmax'},
]

AGG_FUNCTIONS = [
    {'label': 'Mean', 'value': 'mean'},
    {'label': 'Median', 'value': 'median'},
    {'label': 'Sum', 'value': 'sum'},
    {'label': 'Count', 'value': 'count'},
    {'label': 'Min', 'value': 'min'},
    {'label': 'Max', 'value': 'max'},
    {'label': 'Standard Deviation', 'value': 'std'},
]
LINESTYLES = ['-', '--', '-.', ':']
LEG_POS    = ['right', 'bottom']
PALETTES   = ['deep','muted','pastel','bright','dark','colorblind']

DEFAULT_STYLE = {
    'title': 'My Figure',
    'palette': 'deep',
    'legend_pos': 'right',
    'fig_width': 12,
    'fig_height': 6,
    'title_fontsize': 16,
    'xlabel_fontsize': 12,
    'ylabel_fontsize': 12,
    'xtick_fontsize': 10,
    'ytick_fontsize': 10,
    'legend_fontsize': 10,    # Added: control legend font size
    'legend_padding': 5,      # Added: control legend padding from plot
    'legend_margin': 0.15,    # Added: control margin space for legend
    'tight_layout': True,     # Added: option to disable tight_layout
    'auto_adjust': True       # Added: fallback to manual adjustment if tight_layout fails
}

DEFAULT_TRACE = {
    'x': None, 'y': None, 'label': None,
    'color_by': None,  # Added: column to color by
    'use_diverging': False,
    'mode': 'scatter',
    'marker': 'o', 'marker_color': None, 'marker_size': 50,
    'line_style': '-', 'line_color': None, 'line_width': 2,
    'xticks': [], 'yticks': [], 'tick_rotation': 45,
    'xlim': [], 'ylim': [],
    'grid': False, 'grid_style': '--', 'grid_color': '#cccccc', 'grid_width': 1,
    'vline': None, 'hline': None,
    'arrow_x': None, 'arrow_y': None, 'arrow_text': None,
    'arrow_style': '->',          # ← NEW: Arrow style
    'arrow_color': None,          # ← NEW: Arrow color  
    'arrow_text_color': None,     # ← NEW: Text color (independent)
    'arrow_sync_colors': True,    # ← NEW: Sync text color with arrow
    'arrow_fontsize': 10,         # ← NEW: Text font size
    'row': 1, 'col': 1,
    'xlabel': None, 'ylabel': None
}


def get_heatmap_colormap(palette_name, diverging=True):
    """Convert palette name to appropriate colormap for heatmaps"""
    
    # Map palette names to appropriate colormaps
    palette_to_cmap = {
        'deep': 'RdYlBu_r' if diverging else 'viridis',
        'muted': 'RdBu_r' if diverging else 'plasma', 
        'pastel': 'PiYG_r' if diverging else 'cividis',
        'bright': 'RdYlGn_r' if diverging else 'inferno',
        'dark': 'PRGn_r' if diverging else 'magma',
        'colorblind': 'RdBu_r' if diverging else 'viridis',
    }
    
    # Try to get mapped colormap
    if palette_name in palette_to_cmap:
        return palette_to_cmap[palette_name]
    
    # Try using the palette name directly (might be a valid colormap)
    try:
        import matplotlib.pyplot as plt
        plt.get_cmap(palette_name)
        return palette_name
    except:
        pass
    
    # Fallback to default colormaps
    if diverging:
        return 'RdBu_r'  # Good diverging colormap for correlations
    else:
        return 'viridis'  # Good sequential colormap

def resolve_color(color, palette_name):
    """Convert color names, hex values or palette indices to usable colors from the current palette"""
    if not color or str(color).strip() == '':
        return None
    
    # If it's already a hex color, use it directly
    if str(color).startswith('#'):
        return color
    
    # Try to interpret as a palette index first
    try:
        pal = sns.color_palette(palette_name)
        idx = int(color)
        if 0 <= idx < len(pal):
            return pal[idx]
    except (ValueError, TypeError):
        pass
    
    # Map common color names to palette positions for visual consistency
    # This ensures manual colors match the selected palette's style
    color_name_mapping = {
        'blue': 0,      # Usually the first color in most palettes
        'orange': 1,    # Usually second 
        'green': 2,     # Usually third
        'red': 3,       # Usually fourth
        'purple': 4,    # Usually fifth
        'brown': 5,     # Usually sixth
        'pink': 6,      # Usually seventh
        'gray': 7,      # Usually eighth
        'olive': 8,     # Usually ninth
        'cyan': 9,      # Usually tenth
        # Alternative names
        'grey': 7,
        'violet': 4,
        'magenta': 6,
        'yellow': 1,    # Often similar to orange position
        'black': 7,     # Use gray position for black
    }
    
    # Check if it's a color name we can map to the palette
    color_lower = str(color).lower()
    if color_lower in color_name_mapping:
        pal = sns.color_palette(palette_name)
        palette_idx = color_name_mapping[color_lower]
        # Use modulo to wrap around if palette is shorter
        if palette_idx < len(pal):
            return pal[palette_idx]
        else:
            return pal[palette_idx % len(pal)]
    
    # If it's a valid CSS color name but not in our mapping, 
    # find the closest palette color
    if color_lower in CSS_COLORS:
        # For unmapped CSS colors, try to find a reasonable palette color
        pal = sns.color_palette(palette_name)
        # Use a simple mapping for common cases
        fallback_mapping = {
            'yellow': 1,  # Usually orange-ish
            'black': 7,   # Usually gray-ish  
            'white': 7,   # Usually gray-ish
        }
        if color_lower in fallback_mapping:
            idx = fallback_mapping[color_lower]
            return pal[idx % len(pal)]
        else:
            # For other unmapped colors, use the first palette color
            return pal[0]
    
    # If nothing matches, return the color as-is (might be a valid matplotlib color)
    return color

def create_seaborn_colormap(base_color, palette_name, complementary=False, categorical=False, num_categories=None):
    """Create a colormap using seaborn's color palette functionality"""
    
    if categorical:
        # For categorical data, create a palette centered around the marker color
        if base_color:
            # Convert base_color to RGB if it's not already
            if isinstance(base_color, str):
                if base_color.startswith('#'):
                    base_rgb = mcolors.to_rgb(base_color)
                elif base_color in mcolors.CSS4_COLORS:
                    base_rgb = mcolors.to_rgb(base_color)
                else:
                    # Try to interpret as a seaborn palette index
                    try:
                        pal = sns.color_palette(palette_name)
                        idx = int(base_color)
                        if 0 <= idx < len(pal):
                            base_rgb = pal[idx]
                        else:
                            base_rgb = pal[0]
                    except:
                        # Default to the first color in the palette
                        base_rgb = sns.color_palette(palette_name)[0]
            else:
                # Assume it's already an RGB tuple
                base_rgb = base_color
            
            # Create a palette based on the hue of the base color
            h, s, v = mcolors.rgb_to_hsv(base_rgb)
            
            # Create colors with the same hue but different saturation/value
            colors = []
            for i in range(num_categories):
                # Vary saturation and value
                new_s = 0.4 + 0.6 * (i / (num_categories - 1)) if num_categories > 1 else 0.7
                new_v = 0.7 + 0.3 * (i / (num_categories - 1)) if num_categories > 1 else 0.9
                colors.append(mcolors.hsv_to_rgb((h, new_s, new_v)))
            
            # Make sure base_rgb is in the middle of the palette
            mid_idx = num_categories // 2
            colors[mid_idx] = base_rgb
            
            return ListedColormap(colors)
        else:
            # If no base color, use seaborn's categorical palette
            return ListedColormap(sns.color_palette(palette_name, n_colors=num_categories))
    else:
        # For continuous data
        if complementary:
            # For diverging data (positive and negative values)
            if base_color:
                # Create a custom diverging colormap centered on the base color
                if isinstance(base_color, str):
                    base_rgb = mcolors.to_rgb(base_color)
                else:
                    base_rgb = base_color
                
                # Create complementary color for the negative end
                h, s, v = mcolors.rgb_to_hsv(base_rgb)
                comp_h = (h + 0.5) % 1.0  # Complementary hue
                comp_rgb = mcolors.hsv_to_rgb((comp_h, s, v))
                
                # Create a custom diverging colormap
                return LinearSegmentedColormap.from_list(
                    'custom_diverging', 
                    [comp_rgb, (0.95, 0.95, 0.95), base_rgb]
                )
            else:
                # Use seaborn's diverging palette
                return sns.diverging_palette(220, 20, as_cmap=True)
        else:
            # For sequential data
            if base_color:
                # Create a sequential palette based on the base color
                if isinstance(base_color, str):
                    return sns.light_palette(base_color, as_cmap=True)
                else:
                    # Convert RGB to hex
                    hex_color = mcolors.rgb2hex(base_color)
                    return sns.light_palette(hex_color, as_cmap=True)
            else:
                # Default sequential palette
                return sns.color_palette(palette_name, as_cmap=True)

def create_plot(df, config):
    """
    Create a plot based on the configuration but don't save it.
    
    This function supports virtually any kind of 2D visualization through the config,
    including data transformations, customized plots, and composite visualizations.
    
    Parameters:
    - df: pandas DataFrame containing the data
    - config: dict with 'style' and 'traces' keys defining the plot configuration
    
    Returns:
    - fig: matplotlib Figure object
    - df_sub: pandas DataFrame with the subset of data used for plotting
    """
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap
    from matplotlib.ticker import PercentFormatter
    import scipy.stats as stats
    from collections import defaultdict
    import warnings
    
    # Suppress specific matplotlib warnings
    warnings.filterwarnings('ignore', message='.*tight_layout.*')
    warnings.filterwarnings('ignore', message='.*Ignoring fixed.*limits.*')
    
    style = config['style']
    traces = config['traces']
    palette = style.get('palette', 'deep')

    # Extract all columns used in traces (including for transforms)
    used_cols = set()
    for tr in traces:
        # Basic x and y columns
        if tr.get('x'): used_cols.add(tr['x'])
        if tr.get('y'): used_cols.add(tr['y'])
        if tr.get('color_by'): used_cols.add(tr['color_by'])
        if tr.get('size_by'): used_cols.add(tr['size_by'])
        if tr.get('group_by'): used_cols.add(tr['group_by'])
        
        # Additional columns for specialized plots
        if tr.get('z'): used_cols.add(tr['z'])
        if tr.get('error_y'): used_cols.add(tr['error_y'])
        if tr.get('error_x'): used_cols.add(tr['error_x'])
        
        # Columns for transforms
        transform_cols = tr.get('transform_cols', [])
        if isinstance(transform_cols, list):
            used_cols.update(transform_cols)
        
        # Multiple columns for aggregation
        agg_cols = tr.get('agg_cols', [])
        if isinstance(agg_cols, list):
            used_cols.update(agg_cols)
    
    # Get valid columns and determine valid traces based on plot type requirements
    valid_cols = [col for col in used_cols if col in df.columns]
    
    # For correlation plots, we need all numeric columns
    has_correlation_plots = any(tr.get('kind') in ['corr_pearson', 'corr_spearman'] for tr in traces)
    if has_correlation_plots:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        valid_cols.extend(numeric_cols)
        valid_cols = list(set(valid_cols))  # Remove duplicates
    
    # Determine which traces are valid based on plot type requirements
    valid_traces = []
    for tr in traces:
        plot_kind = tr.get('kind', None)
        x_col = tr.get('x')
        y_col = tr.get('y')
        
        # Check if this trace has the required columns for its plot type
        if plot_kind in ['hist', 'kde', 'density']:
            # These plots only need X column
            if x_col and x_col in df.columns:
                valid_traces.append(tr)
        elif plot_kind == 'bar':
            # Bar plots can work with just X (count plot) or X+Y (value plot)
            if x_col and x_col in df.columns:
                valid_traces.append(tr)
        elif plot_kind in ['corr_pearson', 'corr_spearman']:
            # Correlation plots - check if user specified columns or use all numeric
            if x_col and y_col and x_col in df.columns and y_col in df.columns:
                # User specified X and Y - check if they're numeric
                if pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col]):
                    valid_traces.append(tr)
            else:
                # No specific columns - check if we have enough numeric columns in original dataframe
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    valid_traces.append(tr)
        else:
            # Regular plots need both X and Y columns
            if x_col and y_col and x_col in df.columns and y_col in df.columns:
                valid_traces.append(tr)
    
    if not valid_traces:
        # Create a simple empty figure with more specific error message
        fig, ax = plt.subplots(1, 1, figsize=(style['fig_width'], style['fig_height']))
        
        # Determine what kind of error message to show
        error_messages = []
        for tr in traces:
            plot_kind = tr.get('kind', None)
            x_col = tr.get('x')
            y_col = tr.get('y')
            
            if plot_kind in ['hist', 'kde', 'density']:
                if not x_col:
                    error_messages.append(f"• {plot_kind.upper()} plot requires X column to be selected")
                elif x_col not in df.columns:
                    error_messages.append(f"• {plot_kind.upper()} plot: X column '{x_col}' not found in data")
            elif plot_kind == 'bar':
                if not x_col:
                    error_messages.append(f"• BAR plot requires X column to be selected")
                elif x_col not in df.columns:
                    error_messages.append(f"• BAR plot: X column '{x_col}' not found in data")
            elif plot_kind in ['corr_pearson', 'corr_spearman']:
                # Check correlation plot requirements
                if x_col and y_col:
                    # User specified columns - check if they exist and are numeric
                    missing_cols = []
                    if x_col not in df.columns:
                        missing_cols.append(f"X column '{x_col}' (not found)")
                    elif not pd.api.types.is_numeric_dtype(df[x_col]):
                        missing_cols.append(f"X column '{x_col}' (not numeric)")
                    
                    if y_col not in df.columns:
                        missing_cols.append(f"Y column '{y_col}' (not found)")
                    elif not pd.api.types.is_numeric_dtype(df[y_col]):
                        missing_cols.append(f"Y column '{y_col}' (not numeric)")
                    
                    if missing_cols:
                        error_messages.append(f"• {plot_kind.upper()}: {', '.join(missing_cols)}")
                else:
                    # No specific columns - check if we have enough numeric columns
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) < 2:
                        error_messages.append(f"• {plot_kind.upper()}: Need at least 2 numeric columns for correlation")
            else:
                # Regular plots
                missing_cols = []
                if not x_col:
                    missing_cols.append("X column")
                elif x_col not in df.columns:
                    missing_cols.append(f"X column '{x_col}' (not found)")
                    
                if not y_col:
                    missing_cols.append("Y column")
                elif y_col not in df.columns:
                    missing_cols.append(f"Y column '{y_col}' (not found)")
                    
                if missing_cols:
                    plot_name = plot_kind.upper() if plot_kind else "SCATTER/LINE"
                    error_messages.append(f"• {plot_name} plot requires: {', '.join(missing_cols)}")
        
        if not error_messages:
            error_messages = ["• Please select appropriate columns for your plot type"]
        
        error_text = "Cannot create plot:\n" + "\n".join(error_messages)
        error_text += "\n\nNote: Histogram, KDE, Density, and Bar plots only need X column."
        error_text += "\nBar plots with Y column show values; without Y column show counts."
        error_text += "\nOther plots need both X and Y columns."
        
        ax.text(0.5, 0.5, error_text,
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=11, 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
        ax.set_axis_off()
        fig.suptitle(style['title'], fontsize=style['title_fontsize'])
        return fig, None
    
    # Create the subset dataframe with only the columns we need
    df_sub = df[valid_cols].copy()
    
    # Determine grid size
    max_row = max((tr.get('row', 1) for tr in valid_traces), default=1)
    max_col = max((tr.get('col', 1) for tr in valid_traces), default=1)

    # Calculate figure size with better space allocation
    legend_pos = style.get('legend_pos', 'right')
    base_width = style['fig_width']
    base_height = style['fig_height']
    
    # More generous space allocation for complex layouts
    if legend_pos == 'right':
        fig_w = base_width * 1.25  # More space for right legend
        fig_h = base_height
    else:  # bottom
        fig_w = base_width
        fig_h = base_height * 1.2  # More space for bottom legend
    
    # Additional space if we have multiple subplots
    if max_row > 1 or max_col > 1:
        fig_w = max(fig_w, base_width * max_col * 0.8 + 2)
        fig_h = max(fig_h, base_height * max_row * 0.6 + 2)

    # Set the theme
    sns.set_theme(style=style.get('theme_style', 'ticks'), palette=palette)
    
    # Create figure and axes
    fig, axes = plt.subplots(max_row, max_col, figsize=(fig_w, fig_h), squeeze=False)

    # Set global font sizes
    plt.rc('legend', fontsize=style.get('legend_fontsize', 10))
    plt.rc('axes', titlesize=style.get('title_fontsize', 16))
    plt.rc('axes', labelsize=style.get('label_fontsize', 12))
    plt.rc('xtick', labelsize=style.get('xtick_fontsize', 10))
    plt.rc('ytick', labelsize=style.get('ytick_fontsize', 10))

    # Group traces by cell (row, col)
    cell_traces = defaultdict(list)
    for tr in valid_traces:
        cell_traces[(tr['row'], tr['col'])].append(tr)

    # Track legend handles and labels and colorbars
    all_handles, all_labels = [], []
    color_mappables = []  # To store colorbar information
    
    # Process each cell in the grid
    for (r, c), trace_list in cell_traces.items():
        ax = axes[r-1][c-1]
        primary_x = trace_list[0]['x']
        ax2 = None  # Initialize ax2 for each subplot
        
        # Apply font sizes to this specific axes
        ax.tick_params(axis='x', labelsize=style['xtick_fontsize'])
        ax.tick_params(axis='y', labelsize=style['ytick_fontsize'])
        ax.xaxis.label.set_fontsize(style['xlabel_fontsize'])
        ax.yaxis.label.set_fontsize(style['ylabel_fontsize'])
        
        # Process each trace in this cell
        for tr_idx, tr in enumerate(trace_list):
            plot_kind = tr.get('kind', None)
            
            # Check if we have the required columns for this plot type
            if plot_kind in ['hist', 'kde', 'density']:
                if not tr['x']:
                    continue  # Skip if no X column for univariate plots
            elif plot_kind == 'bar':
                if not tr['x']:
                    continue  # Skip if no X column for bar plots
            elif plot_kind in ['corr_pearson', 'corr_spearman']:
                # Correlation plots don't need specific X/Y columns
                pass
            else:
                # Regular plots need both X and Y
                if not tr['x'] or not tr['y']:
                    continue
            
            # Check for plot kind and x-column match (for secondary y-axis)
            
            # Determine which axis to use
            # Use secondary y-axis if:
            # 1. Not the first trace in this cell (tr_idx > 0)
            # 2. Same x-column as primary trace
            # 3. Not a plot type that needs the full subplot space
            plots_needing_full_space = ['corr_pearson', 'corr_spearman', 'heatmap']
            
            should_use_secondary = (
                tr_idx > 0 and 
                tr['x'] == primary_x and 
                plot_kind not in plots_needing_full_space
            )
            
            if should_use_secondary:
                # Need secondary y-axis for plots that share x-axis
                if ax2 is None:
                    ax2 = ax.twinx()
                    # Apply font sizes to secondary y-axis
                    ax2.tick_params(axis='y', labelsize=style['ytick_fontsize'])
                    ax2.yaxis.label.set_fontsize(style['ylabel_fontsize'])
                plot_ax = ax2
            else:
                plot_ax = ax
            
            # Apply data transformations (when specified)
            local_df = df_sub.copy()
            
            # Handle separate X and Y transformations
            transform_x = tr.get('transform_x', None)
            transform_y = tr.get('transform_y', None)
            
            def apply_transform(df, col, transform_type, suffix):
                """Apply transformation to a specific column"""
                if not transform_type or col not in df.columns:
                    return col
                
                new_col_name = f'{col}_{suffix}'
                
                if transform_type == 'log':
                    # Log transform (handles zeros and negatives)
                    min_positive = df[col][df[col] > 0].min() if any(df[col] > 0) else 1
                    df[new_col_name] = np.log(df[col] + min_positive/10)
                elif transform_type == 'sqrt':
                    # Square root transform
                    df[new_col_name] = np.sqrt(np.maximum(df[col], 0))
                elif transform_type == 'square':
                    # Square transform
                    df[new_col_name] = df[col] ** 2
                elif transform_type == 'inverse':
                    # Inverse transform (1/x)
                    df[new_col_name] = 1 / (df[col] + 1e-10)
                elif transform_type == 'zscore':
                    # Z-score standardization
                    df[new_col_name] = stats.zscore(df[col], nan_policy='omit')
                elif transform_type == 'minmax':
                    # Min-max scaling (0 to 1)
                    min_val = df[col].min()
                    max_val = df[col].max()
                    if max_val > min_val:
                        df[new_col_name] = (df[col] - min_val) / (max_val - min_val)
                    else:
                        df[new_col_name] = 0
                
                return new_col_name
            
            # Apply transformations to X and Y columns independently
            original_x_col = tr.get('x')
            original_y_col = tr.get('y')
            
            if transform_x and original_x_col:
                x_col = apply_transform(local_df, original_x_col, transform_x, f'x_{transform_x}')
            else:
                x_col = original_x_col
                
            if transform_y and original_y_col:
                y_col = apply_transform(local_df, original_y_col, transform_y, f'y_{transform_y}')
            else:
                y_col = original_y_col
            
            # Check if we need to transform the data (legacy support)
            transform_type = tr.get('transform', None)
            if transform_type:
                transform_cols = tr.get('transform_cols', [tr.get('y')])
                
                # Apply the requested transformation
                if transform_type == 'log':
                    # Log transform (handles zeros and negatives)
                    for col in transform_cols:
                        if col in local_df.columns:
                            # Add small constant to avoid log(0)
                            min_positive = local_df[col][local_df[col] > 0].min() if any(local_df[col] > 0) else 1
                            local_df[f'{col}_log'] = np.log(local_df[col] + min_positive/10)
                            # Update the trace to use transformed column
                            if tr.get('y') == col:
                                y_col = f'{col}_log'
                            if tr.get('x') == col:
                                x_col = f'{col}_log'
                
                elif transform_type == 'sqrt':
                    # Square root transform
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_sqrt'] = np.sqrt(np.maximum(local_df[col], 0))
                            if tr.get('y') == col:
                                y_col = f'{col}_sqrt'
                            if tr.get('x') == col:
                                x_col = f'{col}_sqrt'
                
                elif transform_type == 'square':
                    # Square transform
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_squared'] = local_df[col] ** 2
                            if tr.get('y') == col:
                                y_col = f'{col}_squared'
                            if tr.get('x') == col:
                                x_col = f'{col}_squared'
                
                elif transform_type == 'inverse':
                    # Inverse transform (1/x)
                    for col in transform_cols:
                        if col in local_df.columns:
                            # Avoid division by zero
                            local_df[f'{col}_inverse'] = 1 / (local_df[col] + 1e-10)
                            if tr.get('y') == col:
                                y_col = f'{col}_inverse'
                            if tr.get('x') == col:
                                x_col = f'{col}_inverse'
                
                elif transform_type == 'zscore':
                    # Z-score standardization
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_zscore'] = stats.zscore(local_df[col], nan_policy='omit')
                            if tr.get('y') == col:
                                y_col = f'{col}_zscore'
                            if tr.get('x') == col:
                                x_col = f'{col}_zscore'
                
                elif transform_type == 'minmax':
                    # Min-max scaling (0 to 1)
                    for col in transform_cols:
                        if col in local_df.columns:
                            min_val = local_df[col].min()
                            max_val = local_df[col].max()
                            if max_val > min_val:
                                local_df[f'{col}_minmax'] = (local_df[col] - min_val) / (max_val - min_val)
                            else:
                                local_df[f'{col}_minmax'] = 0
                            if tr.get('y') == col:
                                y_col = f'{col}_minmax'
                            if tr.get('x') == col:
                                x_col = f'{col}_x'
            
            # Aggregation for grouped data
            group_by = tr.get('group_by')
            if group_by and group_by in local_df.columns:
                agg_function = tr.get('agg_function', 'mean')
                
                # Columns to aggregate
                agg_cols = tr.get('agg_cols', [])
                if not agg_cols and tr.get('y') and tr.get('y') in local_df.columns:
                    agg_cols = [tr.get('y')]
                
                if agg_cols:
                    # Create aggregation dictionary
                    agg_dict = {col: agg_function for col in agg_cols if col in local_df.columns}
                    
                    if agg_dict:
                        # Perform aggregation
                        grouped_df = local_df.groupby(group_by).agg(agg_dict)
                        
                        # Reset index to make the groupby column available again
                        grouped_df = grouped_df.reset_index()
                        
                        # Use the grouped dataframe for plotting
                        local_df = grouped_df
            
            # Get x and y columns for plotting (already transformed if needed)
            # For some plot types, we only need X column
            if plot_kind in ['hist', 'kde', 'density']:
                # These are univariate plots - use X column as the data
                data_col = x_col
            else:
                # Regular bivariate plots - use both X and Y
                data_col = None  # Will use both x_col and y_col
            
            # Resolve colors according to the palette - ensure all plot types use these
            sc_color = resolve_color(tr.get('marker_color'), palette)
            ln_color = resolve_color(tr.get('line_color'), palette)
            
            # Get palette colors as fallbacks for ALL plot types
            palette_colors = sns.color_palette(palette)
            default_color = palette_colors[tr_idx % len(palette_colors)]
            secondary_color = palette_colors[(tr_idx + 1) % len(palette_colors)]
            
            # Use palette colors if no specific colors are set
            if not sc_color:
                sc_color = default_color
            if not ln_color:
                ln_color = secondary_color
            
            # Generate auto legend labels
            if not tr.get('label'):
                if plot_kind in ['hist', 'kde', 'density']:
                    base_label = x_col  # Use X column name for univariate plots
                elif plot_kind == 'bar':
                    if y_col:
                        agg_function = tr.get('agg_function', 'mean')
                        base_label = f"{agg_function.title()}({y_col}) by {x_col}"  # Value bar plot with aggregation
                    else:
                        base_label = f"Count of {x_col}"    # Count bar plot
                else:
                    base_label = y_col  # Use Y column name as base label for bivariate plots
            else:
                base_label = tr.get('label')
            
            # Check for color mapping
            color_by = tr.get('color_by')
            use_diverging = tr.get('use_diverging', False)
            
            colors = sc_color  # Default coloring

            if color_by and color_by in local_df.columns:
                # Get the data for coloring
                color_data = local_df[color_by]
                
                # Skip if all values are NaN
                if not color_data.isna().all():
                    # Check if the column is categorical or numeric
                    is_categorical = (color_data.dtype.name in ['object', 'category'] or 
                                     len(color_data.dropna().unique()) < 10)
                    
                    if is_categorical:
                        # Handle categorical data
                        categories = sorted(color_data.dropna().unique())
                        num_categories = len(categories)
                        cat_map = {cat: i for i, cat in enumerate(categories)}
                        
                        # Use the palette to get a base color if marker_color not specified
                        if sc_color is None:
                            pal = sns.color_palette(palette)
                            sc_color = pal[0]
                        
                        # Create a categorical colormap centered on marker color
                        if isinstance(sc_color, str):
                            if sc_color.startswith('#'):
                                base_rgb = mcolors.to_rgb(sc_color)
                            else:
                                base_rgb = mcolors.to_rgb(sc_color) 
                        else:
                            base_rgb = sc_color
                            
                        # Generate a color palette centered around the base color
                        colors_list = []
                        base_h, base_s, base_v = mcolors.rgb_to_hsv(base_rgb)
                        
                        # Choose evenly spaced colors around the base color's hue
                        for i in range(num_categories):
                            hue_shift = (i - num_categories//2) * (0.8 / max(num_categories, 1))
                            new_h = (base_h + hue_shift) % 1.0
                            new_s = min(1.0, base_s * 0.8 + 0.2)
                            new_v = min(1.0, base_v * 0.8 + 0.2)
                            colors_list.append(mcolors.hsv_to_rgb((new_h, new_s, new_v)))
                        
                        # Place the base color in the middle of the palette
                        if num_categories > 1:
                            mid_idx = num_categories // 2
                            colors_list[mid_idx] = base_rgb
                            
                        cmap = ListedColormap(colors_list)
                        
                        # Setup for colorbar
                        norm = mcolors.BoundaryNorm(np.arange(num_categories + 1) - 0.5, num_categories)
                        sm = ScalarMappable(cmap=cmap, norm=norm)
                        sm.set_array([])
                        
                        # Store for later colorbar creation
                        color_mappables.append({
                            'mappable': sm,
                            'ax': plot_ax,
                            'label': color_by,
                            'categorical': True,
                            'categories': categories
                        })
                        
                        # Map categories to colors for the scatter plot
                        colors = [colors_list[cat_map[val]] if pd.notna(val) else (0.7, 0.7, 0.7, 1.0) for val in color_data]
                        
                    else:
                        # Handle numerical data
                        color_data_clean = color_data.dropna()
                        
                        # Skip if all values are the same
                        if len(color_data_clean.unique()) > 1:
                            # Use marker color for the colormap
                            if sc_color is None:
                                pal = sns.color_palette(palette)
                                sc_color = pal[0]
                            
                            # Prepare base color for colormap
                            if isinstance(sc_color, str):
                                if sc_color.startswith('#'):
                                    base_rgb = mcolors.to_rgb(sc_color)
                                else:
                                    base_rgb = mcolors.to_rgb(sc_color)
                            else:
                                base_rgb = sc_color
                                
                            # Create complementary color (opposite hue)
                            h, s, v = mcolors.rgb_to_hsv(base_rgb)
                            comp_h = (h + 0.5) % 1.0
                            comp_rgb = mcolors.hsv_to_rgb((comp_h, s, v))
                            
                            # Process based on diverging or sequential colormap
                            if use_diverging:
                                # Calculate percentage change from median for diverging scale
                                median_val = color_data_clean.median()
                                
                                # Avoid division by zero
                                if median_val != 0:
                                    # Calculate percentage change from median
                                    percent_change = ((color_data_clean - median_val) / abs(median_val)) * 100
                                    # Create a symmetric scale for the colormap
                                    max_change = max(abs(percent_change.min()), abs(percent_change.max()))
                                    vmin, vmax = -max_change, max_change
                                    
                                    # Create a diverging colormap
                                    cmap = LinearSegmentedColormap.from_list(
                                        'custom_diverging', 
                                        [comp_rgb, (0.95, 0.95, 0.95), base_rgb]
                                    )
                                    
                                    # Create a normalizer for percentage change
                                    norm = Normalize(vmin=vmin, vmax=vmax)
                                    
                                    # Setup for colorbar
                                    sm = ScalarMappable(cmap=cmap, norm=norm)
                                    sm.set_array([])
                                    
                                    # Store for colorbar creation with special percent change label
                                    color_mappables.append({
                                        'mappable': sm,
                                        'ax': plot_ax,
                                        'label': f"{color_by} (% change from median={median_val:.2f})",
                                        'categorical': False
                                    })
                                    
                                    # Map percentage changes to colors
                                    colors = []
                                    for val in color_data:
                                        if pd.notna(val):
                                            pct = ((val - median_val) / abs(median_val)) * 100
                                            colors.append(cmap(norm(pct)))
                                        else:
                                            # NaN values are gray
                                            colors.append((0.7, 0.7, 0.7, 1.0))
                                else:
                                    # If median is zero, fall back to regular coloring
                                    has_both = (color_data_clean.min() < 0) and (color_data_clean.max() > 0)
                                    
                                    if has_both:
                                        cmap = LinearSegmentedColormap.from_list(
                                            'custom_diverging', 
                                            [comp_rgb, (0.95, 0.95, 0.95), base_rgb]
                                        )
                                    else:
                                        try:
                                            cmap = sns.light_palette(sc_color, as_cmap=True)
                                        except:
                                            cmap = sns.color_palette(palette, as_cmap=True)
                                    
                                    # Create normalizer
                                    norm = Normalize(vmin=color_data_clean.min(), vmax=color_data_clean.max())
                                    
                                    # Setup for colorbar
                                    sm = ScalarMappable(cmap=cmap, norm=norm)
                                    sm.set_array([])
                                    
                                    # Store for colorbar creation
                                    color_mappables.append({
                                        'mappable': sm,
                                        'ax': plot_ax,
                                        'label': color_by,
                                        'categorical': False
                                    })
                                    
                                    # Map numerical values to colors
                                    colors = [cmap(norm(val)) if pd.notna(val) else (0.7, 0.7, 0.7, 1.0) for val in color_data]
                            else:
                                # Use regular numeric coloring
                                has_both = (color_data_clean.min() < 0) and (color_data_clean.max() > 0)
                                
                                # Create appropriate colormap
                                if has_both:
                                    cmap = LinearSegmentedColormap.from_list(
                                        'custom_diverging', 
                                        [comp_rgb, (0.95, 0.95, 0.95), base_rgb]
                                    )
                                else:
                                    try:
                                        if isinstance(sc_color, str):
                                            cmap = sns.light_palette(sc_color, as_cmap=True)
                                        else:
                                            hex_color = mcolors.rgb2hex(sc_color)
                                            cmap = sns.light_palette(hex_color, as_cmap=True)
                                    except:
                                        # Fallback to color palette
                                        cmap = sns.color_palette(palette, as_cmap=True)
                                
                                # Create normalizer
                                if has_both:
                                    vmin, vmax = color_data_clean.min(), color_data_clean.max()
                                    max_abs = max(abs(vmin), abs(vmax))
                                    norm = Normalize(vmin=-max_abs, vmax=max_abs)
                                else:
                                    norm = Normalize(vmin=color_data_clean.min(), vmax=color_data_clean.max())
                                
                                # Setup for colorbar
                                sm = ScalarMappable(cmap=cmap, norm=norm)
                                sm.set_array([])
                                
                                # Store for colorbar creation
                                color_mappables.append({
                                    'mappable': sm,
                                    'ax': plot_ax,
                                    'label': color_by,
                                    'categorical': False
                                })
                                
                                # Map numerical values to colors, handling NaN values
                                colors = [cmap(norm(val)) if pd.notna(val) else (0.7, 0.7, 0.7, 1.0) for val in color_data]
            
            # Check for size mapping
            size_by = tr.get('size_by')
            if size_by and size_by in local_df.columns:
                # Size by column value
                size_data = local_df[size_by]
                # Scale the sizes
                size_min = tr.get('size_min', 10)
                size_max = tr.get('size_max', 200)
                # Normalize to 0-1 range then scale to desired range
                size_values = size_data - size_data.min()
                if size_values.max() > 0:
                    size_values = size_values / size_values.max()
                    size_values = size_min + size_values * (size_max - size_min)
                else:
                    size_values = np.ones_like(size_data) * tr.get('marker_size', 50)
            else:
                size_values = tr.get('marker_size', 50)
            
            # Plot based on kind
            scatter_label = f"{base_label} data" if tr.get('mode') == 'scatter+line' else base_label
            line_label = f"{base_label} line" if tr.get('mode') == 'scatter+line' else base_label
            
            # Extract any additional kwargs from the trace config
            plot_kwargs = {}
            for key, value in tr.items():
                if key.startswith('kwargs_'):
                    # Remove the 'kwargs_' prefix for the actual parameter
                    actual_key = key[7:]
                    plot_kwargs[actual_key] = value
            
            if plot_kind == 'scatter' or (not plot_kind and tr.get('mode', 'scatter') in ['scatter', 'scatter+line']):
                # Scatter plot
                if color_by and color_by in local_df.columns:
                    # For colored scatter, use matplotlib directly for per-point colors
                    sc = plot_ax.scatter(
                        local_df[x_col], local_df[y_col],
                        marker=tr.get('marker', 'o'), 
                        s=size_values,
                        c=colors, 
                        label=scatter_label,
                        **plot_kwargs  # Additional parameters from JSON
                    )
                else:
                    # Use seaborn for standard scatterplot
                    sc = sns.scatterplot(
                        x=local_df[x_col], y=local_df[y_col],
                        marker=tr.get('marker', 'o'), 
                        s=size_values,
                        color=sc_color,  # Now always has palette color
                        label=scatter_label,
                        ax=plot_ax, 
                        legend=False,
                        **plot_kwargs  # Additional parameters from JSON
                    )
            
            if plot_kind == 'line' or (not plot_kind and tr.get('mode', 'scatter') in ['line', 'scatter+line']):
                # Line plot
                ln = sns.lineplot(
                    x=local_df[x_col], y=local_df[y_col],
                    linestyle=tr.get('line_style', '-'), 
                    linewidth=tr.get('line_width', 2),
                    color=ln_color,  # Now always has palette color
                    label=line_label,
                    ax=plot_ax, 
                    legend=False,
                    **plot_kwargs  # Additional parameters from JSON
                )
            
            elif plot_kind == 'bar':
                # Bar plot - can be count plot (X only) or value plot (X + Y)
                bar_kws = {}
                
                if y_col and y_col in local_df.columns:
                    # Value bar plot: X categories, Y values aggregated by function
                    agg_function = tr.get('agg_function', 'mean')
                    
                    # Perform aggregation manually to respect user's choice
                    if x_col in local_df.columns:
                        agg_data = local_df.groupby(x_col)[y_col].agg(agg_function).reset_index()
                        
                        if color_by and color_by in local_df.columns:
                            # If color_by is specified, group by both x_col and color_by
                            agg_data = local_df.groupby([x_col, color_by])[y_col].agg(agg_function).reset_index()
                            bar_kws['hue'] = color_by
                            bar_kws['palette'] = palette
                        else:
                            bar_kws['color'] = sc_color
                        
                        # Add any additional kwargs
                        bar_kws.update(plot_kwargs)
                        
                        # Create value bar plot with aggregated data
                        if color_by and color_by in local_df.columns:
                            sns.barplot(
                                data=agg_data, 
                                x=x_col, 
                                y=y_col,
                                hue=color_by,
                                **{k: v for k, v in bar_kws.items() if k not in ['hue']},
                                ax=plot_ax
                            )
                        else:
                            sns.barplot(
                                data=agg_data, 
                                x=x_col, 
                                y=y_col,
                                **bar_kws, 
                                ax=plot_ax
                            )
                        
                        # Update the label to show the aggregation function
                        plot_ax.set_ylabel(f'{agg_function.title()}({y_col})')
                else:
                    # Count bar plot: X categories only, count occurrences
                    if color_by and color_by in local_df.columns:
                        bar_kws['hue'] = color_by
                        bar_kws['palette'] = palette  # Use global palette
                    else:
                        bar_kws['color'] = sc_color  # Now always has palette color
                    
                    # Add any additional kwargs
                    bar_kws.update(plot_kwargs)
                    
                    # Create count bar plot
                    sns.countplot(
                        data=local_df, 
                        x=x_col,
                        **bar_kws, 
                        ax=plot_ax
                    )
            
            elif plot_kind == 'hist':
                # Histogram - univariate plot using X column
                bins = tr.get('bins', 20)
                kde = tr.get('kde', False)
                hist_alpha = tr.get('hist_alpha', 0.7)

                # Create histogram with KDE - use palette colors
                hist_color = sc_color  # Now always has palette color
                
                # Prepare histogram kwargs (don't include kde_kws here)
                hist_kws = {
                    'bins': bins, 
                    'kde': kde,
                    'color': hist_color,
                    'label': base_label,
                    'alpha': hist_alpha
                }
                hist_kws.update(plot_kwargs)  # Add additional kwargs
                
                sns.histplot(
                    data=local_df, 
                    x=local_df[data_col],  # Use X column for histogram
                    ax=plot_ax,
                    **hist_kws
                )
                
                # If KDE is enabled and we need custom styling, add it manually
                if kde and (tr.get('kde_color') or tr.get('line_width', 2) != 2 or tr.get('kde_alpha', 0.8) != 0.8):
                    # Remove the automatic KDE and add our custom one
                    # Get the data for manual KDE
                    kde_data = local_df[data_col].dropna()
                    if len(kde_data) > 1:
                        # Calculate KDE manually and plot
                        from scipy import stats
                        kde_estimator = stats.gaussian_kde(kde_data)
                        
                        # Create x values for KDE curve
                        x_min, x_max = kde_data.min(), kde_data.max()
                        x_range = x_max - x_min
                        x_kde = np.linspace(x_min - 0.1*x_range, x_max + 0.1*x_range, 100)
                        y_kde = kde_estimator(x_kde)
                        
                        # Scale KDE to match histogram height
                        hist_max = max([p.get_height() for p in plot_ax.patches]) if plot_ax.patches else 1
                        y_kde_scaled = y_kde * hist_max / y_kde.max() if y_kde.max() > 0 else y_kde
                        
                        # Plot custom KDE line
                        kde_color = tr.get('kde_color') or tr.get('line_color') or ln_color
                        kde_color = resolve_color(kde_color, palette) or ln_color
                        
                        plot_ax.plot(
                            x_kde, y_kde_scaled,
                            color=kde_color,
                            linewidth=tr.get('line_width', 2),
                            alpha=tr.get('kde_alpha', 0.8),
                            label=f"{base_label} KDE"
                        )
                
                # Set appropriate labels
                if tr.get('xlabel'):
                    plot_ax.set_xlabel(tr.get('xlabel'))
                else:
                    plot_ax.set_xlabel(data_col)  # X column name
                
                if tr.get('ylabel'):
                    plot_ax.set_ylabel(tr.get('ylabel'))
                else:
                    plot_ax.set_ylabel('Frequency')
            
            elif plot_kind == 'kde' or plot_kind == 'density':
                # KDE plot - univariate plot using X column
                kde_color = ln_color  # Now always has palette color
                
                # Prepare KDE kwargs
                kde_kws = {
                    'color': kde_color,
                    'label': base_label,
                    'fill': tr.get('fill', False),
                    'alpha': tr.get('alpha', 0.7),
                    'linewidth': tr.get('line_width', 2)
                }
                kde_kws.update(plot_kwargs)  # Add additional kwargs
                
                sns.kdeplot(
                    data=local_df, 
                    x=data_col,  # Use X column for KDE
                    ax=plot_ax,
                    **kde_kws
                )
                
                # Set appropriate labels
                if tr.get('xlabel'):
                    plot_ax.set_xlabel(tr.get('xlabel'))
                else:
                    plot_ax.set_xlabel(data_col)  # X column name
                
                if tr.get('ylabel'):
                    plot_ax.set_ylabel(tr.get('ylabel'))
                else:
                    plot_ax.set_ylabel('Density')
            
            elif plot_kind == 'box':
                # Box plot
                box_kws = {}
                if color_by and color_by in local_df.columns:
                    box_kws['hue'] = color_by
                    box_kws['palette'] = palette  # Use global palette
                else:
                    box_kws['color'] = sc_color  # Now always has palette color
                
                # Add any additional kwargs
                box_kws.update(plot_kwargs)
                
                # Create box plot
                sns.boxplot(
                    data=local_df, 
                    x=x_col, 
                    y=y_col,
                    **box_kws, 
                    ax=plot_ax
                )
            
            elif plot_kind == 'violin':
                # Violin plot
                violin_kws = {}
                if color_by and color_by in local_df.columns:
                    violin_kws['hue'] = color_by
                    violin_kws['palette'] = palette  # Use global palette
                else:
                    violin_kws['color'] = sc_color  # Now always has palette color
                
                # Add any additional kwargs
                violin_kws.update(plot_kwargs)
                
                # Create violin plot
                sns.violinplot(
                    data=local_df, 
                    x=x_col, 
                    y=y_col,
                    **violin_kws, 
                    ax=plot_ax
                )
            
            elif plot_kind == 'heatmap':
                # Regular Heatmap with X, Y, and Z values
                # Example use case: Sales by Region and Month, Temperature by Latitude and Longitude
                z_col = tr.get('z')  # Z column should be specified in JSON for pivot heatmaps
                if z_col and z_col in local_df.columns:
                    # Group by x and y columns to avoid duplicate entries
                    agg_func = tr.get('agg_func', 'mean')
                    agg_df = local_df.groupby([x_col, y_col])[z_col].agg(agg_func).reset_index()
                    
                    # Create pivot table from aggregated data
                    pivot_data = agg_df.pivot(
                        index=y_col, 
                        columns=x_col, 
                        values=z_col
                    )
                    
                    # Get appropriate colormap (sequential for regular heatmaps)
                    heatmap_cmap = get_heatmap_colormap(palette, diverging=False)
                    
                    # Prepare heatmap kwargs
                    heatmap_kws = {
                        'cmap': heatmap_cmap,  # Use converted colormap
                        'annot': tr.get('annot', False),
                        'fmt': tr.get('fmt', '.2f')
                    }
                    heatmap_kws.update(plot_kwargs)  # Add additional kwargs
                    
                    # Create heatmap with global palette
                    sns.heatmap(
                        pivot_data,
                        ax=plot_ax,
                        **heatmap_kws
                    )
                    plot_ax.set_title(f'{z_col} by {x_col} and {y_col}')
                else:
                    plot_ax.text(0.5, 0.5, 'Heatmap needs X, Y columns and Z column (specify in JSON: "z": "column_name")',
                               ha='center', va='center', transform=plot_ax.transAxes, fontsize=10)
            
            elif plot_kind == 'corr_pearson':
                # Pearson Correlation Heatmap
                # If user specified X and Y columns, use only those
                if x_col and y_col and x_col in local_df.columns and y_col in local_df.columns:
                    # Use only specified X and Y columns
                    corr_data = local_df[[x_col, y_col]]
                else:
                    # Use all numeric columns from original dataframe
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    corr_data = df[numeric_cols]
                
                if len(corr_data.columns) > 1:
                    corr_matrix = corr_data.corr(method='pearson')
                    
                    # Get appropriate colormap for correlation data
                    heatmap_cmap = get_heatmap_colormap(palette, diverging=True)
                    
                    # Prepare correlation heatmap kwargs
                    corr_kws = {
                        'cmap': heatmap_cmap,  # Use converted colormap
                        'annot': tr.get('annot', True),
                        'fmt': tr.get('fmt', '.2f'),
                        'center': 0,  # Center colormap at 0
                        'vmin': -1, 'vmax': 1,  # Correlation range
                        'square': True  # Square cells
                    }
                    corr_kws.update(plot_kwargs)  # Add additional kwargs
                    
                    # Create heatmap with palette colors
                    sns.heatmap(
                        corr_matrix,
                        ax=plot_ax,
                        **corr_kws
                    )
                    # Set title based on whether specific columns were used
                    if x_col and y_col and x_col in local_df.columns and y_col in local_df.columns:
                        plot_ax.set_title(f'Pearson Correlation: {x_col} vs {y_col}')
                    else:
                        plot_ax.set_title(f'Pearson Correlation Matrix')
                else:
                    if x_col and y_col:
                        plot_ax.text(0.5, 0.5, f'Need at least 2 numeric columns for correlation.\nSpecified columns: {x_col}, {y_col}',
                                   ha='center', va='center', transform=plot_ax.transAxes)
                    else:
                        plot_ax.text(0.5, 0.5, 'Need at least 2 numeric columns for correlation',
                                   ha='center', va='center', transform=plot_ax.transAxes)
            
            elif plot_kind == 'corr_spearman':
                # Spearman Correlation Heatmap
                # If user specified X and Y columns, use only those
                if x_col and y_col and x_col in local_df.columns and y_col in local_df.columns:
                    # Use only specified X and Y columns
                    corr_data = local_df[[x_col, y_col]]
                else:
                    # Use all numeric columns from original dataframe
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    corr_data = df[numeric_cols]
                
                if len(corr_data.columns) > 1:
                    corr_matrix = corr_data.corr(method='spearman')
                    
                    # Get appropriate colormap for correlation data
                    heatmap_cmap = get_heatmap_colormap(palette, diverging=True)
                    
                    # Prepare correlation heatmap kwargs
                    corr_kws = {
                        'cmap': heatmap_cmap,  # Use converted colormap
                        'annot': tr.get('annot', True),
                        'fmt': tr.get('fmt', '.2f'),
                        'center': 0,  # Center colormap at 0
                        'vmin': -1, 'vmax': 1,  # Correlation range
                        'square': True  # Square cells
                    }
                    corr_kws.update(plot_kwargs)  # Add additional kwargs
                    
                    # Create heatmap with palette colors
                    sns.heatmap(
                        corr_matrix,
                        ax=plot_ax,
                        **corr_kws
                    )
                    # Set title based on whether specific columns were used
                    if x_col and y_col and x_col in local_df.columns and y_col in local_df.columns:
                        plot_ax.set_title(f'Spearman Correlation: {x_col} vs {y_col}')
                    else:
                        plot_ax.set_title(f'Spearman Correlation Matrix')
                else:
                    if x_col and y_col:
                        plot_ax.text(0.5, 0.5, f'Need at least 2 numeric columns for correlation.\nSpecified columns: {x_col}, {y_col}',
                                   ha='center', va='center', transform=plot_ax.transAxes)
                    else:
                        plot_ax.text(0.5, 0.5, 'Need at least 2 numeric columns for correlation',
                                   ha='center', va='center', transform=plot_ax.transAxes)
            
            # Apply axis customizations
            # Ticks
            if tr.get('xticks'):
                plot_ax.set_xticks(tr.get('xticks'))
            if tr.get('yticks'):
                plot_ax.set_yticks(tr.get('yticks'))
            
            # Tick rotation
            plot_ax.tick_params(axis='x', rotation=tr.get('tick_rotation', 45))
            
            # Axis limits
            if tr.get('xlim'):
                plot_ax.set_xlim(tr.get('xlim'))
            if tr.get('ylim'):
                plot_ax.set_ylim(tr.get('ylim'))
            
            # Grid
            if tr.get('grid', False):
                plot_ax.grid(
                    True, 
                    linestyle=tr.get('grid_style', '--'),
                    color=resolve_color(tr.get('grid_color', '#cccccc'), palette),
                    linewidth=tr.get('grid_width', 1)
                )
            
            # Reference lines
            if tr.get('vline') is not None:
                vline_color = tr.get('vline_color', 'black')
                vline_style = tr.get('vline_style', '-')
                vline_width = tr.get('vline_width', 1)
                plot_ax.axvline(
                    tr.get('vline'), 
                    color=resolve_color(vline_color, palette),
                    linestyle=vline_style,
                    linewidth=vline_width
                )
            
            if tr.get('hline') is not None:
                hline_color = tr.get('hline_color', 'black')
                hline_style = tr.get('hline_style', '-')
                hline_width = tr.get('hline_width', 1)
                plot_ax.axhline(
                    tr.get('hline'), 
                    color=resolve_color(hline_color, palette),
                    linestyle=hline_style,
                    linewidth=hline_width
                )
            
            # ← ENHANCED ARROW ANNOTATION SECTION
            # Annotations/arrows with separate text color control
            if tr.get('arrow_x') is not None and tr.get('arrow_y') is not None and tr.get('arrow_text'):
                # Build arrow properties
                arrow_style = tr.get('arrow_style', '->')
                arrow_props = dict(arrowstyle=arrow_style)
                
                # Set arrow color
                arrow_color = tr.get('arrow_color')
                resolved_arrow_color = None
                if arrow_color:
                    resolved_arrow_color = resolve_color(arrow_color, palette)
                    if resolved_arrow_color:
                        arrow_props['color'] = resolved_arrow_color
                
                # Determine text color
                text_color = 'black'  # Default
                arrow_sync_colors = tr.get('arrow_sync_colors', True)
                
                if arrow_sync_colors and resolved_arrow_color:
                    # Use arrow color for text when sync is enabled
                    text_color = resolved_arrow_color
                else:
                    # Use separate text color when sync is disabled
                    arrow_text_color = tr.get('arrow_text_color')
                    if arrow_text_color:
                        resolved_text_color = resolve_color(arrow_text_color, palette)
                        if resolved_text_color:
                            text_color = resolved_text_color
                
                # Calculate default text position if not provided
                arrow_x = tr.get('arrow_x')
                arrow_y = tr.get('arrow_y')
                text_pos = tr.get('arrow_text_pos')
                if not text_pos:
                    # Offset based on axis ranges
                    x_range = plot_ax.get_xlim()
                    y_range = plot_ax.get_ylim()
                    x_offset = (x_range[1] - x_range[0]) * 0.05
                    y_offset = (y_range[1] - y_range[0]) * 0.05
                    text_pos = (arrow_x + x_offset, arrow_y + y_offset)
                
                plot_ax.annotate(
                    tr.get('arrow_text'),
                    xy=(arrow_x, arrow_y),
                    xytext=text_pos,
                    arrowprops=arrow_props,
                    fontsize=tr.get('arrow_fontsize', 10),
                    color=text_color  # ← Uses determined text color
                )
            
            # Labels (if not already set by specialized plots)
            if not plot_kind in ['hist', 'kde', 'density'] or tr.get('xlabel'):
                if tr.get('xlabel'):
                    plot_ax.set_xlabel(tr.get('xlabel'))
                elif x_col:
                    plot_ax.set_xlabel(x_col)
            
            if not plot_kind in ['hist', 'kde', 'density'] or tr.get('ylabel'):
                if tr.get('ylabel'):
                    plot_ax.set_ylabel(tr.get('ylabel'))
                elif y_col:
                    plot_ax.set_ylabel(y_col)
            
            # Collect legend entries
            h, l = plot_ax.get_legend_handles_labels()
            all_handles.extend(h)
            all_labels.extend(l)

    # Remove empty axes
    occupied = set(cell_traces.keys())
    for i in range(max_row):
        for j in range(max_col):
            if (i+1, j+1) not in occupied:
                fig.delaxes(axes[i][j])

    # Set title
    if style.get('title'):
        fig.suptitle(style.get('title'), fontsize=style.get('title_fontsize', 16), y=0.95)

    # Improved layout management with better space allocation
    legend_margin = style.get('legend_margin', 0.15)
    legend_padding = style.get('legend_padding', 5)
    
    # Calculate space requirements more intelligently
    has_title = bool(style.get('title'))
    title_space = 0.05 if has_title else 0.02
    
    # Base adjustments
    base_adjustments = {
        'left': 0.08,
        'right': 0.95,
        'top': 0.95 - title_space,
        'bottom': 0.08
    }
    
    # Adjust for legend and colorbars
    if color_mappables:
        if legend_pos == 'right':
            # Legend on right, colorbar at bottom
            base_adjustments.update({
                'right': 1 - legend_margin - 0.05,
                'bottom': 0.15
            })
            legend_kwargs = dict(
                loc='center left', 
                bbox_to_anchor=(1.02, 0.5), 
                borderaxespad=legend_padding
            )
        else:
            # Legend at bottom, colorbar on right
            base_adjustments.update({
                'bottom': legend_margin + 0.05,
                'right': 0.85
            })
            legend_kwargs = dict(
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(5, len(set(all_labels))), 
                borderaxespad=legend_padding
            )
    else:
        # No colorbars, just legend
        if legend_pos == 'right':
            base_adjustments['right'] = 1 - legend_margin
            legend_kwargs = dict(
                loc='center left', 
                bbox_to_anchor=(1.02, 0.5), 
                borderaxespad=legend_padding
            )
        else:
            base_adjustments['bottom'] = legend_margin
            legend_kwargs = dict(
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(5, len(set(all_labels))), 
                borderaxespad=legend_padding
            )

    # Apply initial subplot adjustments
    fig.subplots_adjust(**base_adjustments)

    # Create combined legend without duplicates
    unique_labels = {}
    for h, l in zip(all_handles, all_labels):
        if l not in unique_labels:
            unique_labels[l] = h
    
    if unique_labels:
        fig.legend(
            list(unique_labels.values()), 
            list(unique_labels.keys()), 
            **legend_kwargs
        )

    # Add colorbars with improved positioning
    if color_mappables:
        for i, cbar_info in enumerate(color_mappables):
            mappable = cbar_info['mappable']
            label = cbar_info['label']
            
            # Better colorbar positioning to avoid overlap
            if legend_pos == 'right':
                # Horizontal colorbar at bottom
                cbar_height = 0.02
                cbar_bottom = 0.05
                cbar_left = 0.2
                cbar_width = 0.6
                cax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
                orientation = 'horizontal'
            else:
                # Vertical colorbar on right
                cbar_width = 0.02
                cbar_left = 0.88
                cbar_bottom = 0.2
                cbar_height = 0.6
                cax = fig.add_axes([cbar_left, cbar_bottom, cbar_width, cbar_height])
                orientation = 'vertical'
            
            # Create colorbar based on data type
            if cbar_info.get('categorical', False):
                categories = cbar_info['categories']
                num_categories = len(categories)
                boundaries = np.arange(num_categories + 1) - 0.5
                norm = mcolors.BoundaryNorm(boundaries, num_categories)
                
                cbar = fig.colorbar(
                    mappable, 
                    cax=cax,
                    orientation=orientation,
                    spacing='proportional',
                    ticks=np.arange(num_categories),
                    boundaries=boundaries
                )
                cbar.set_ticklabels(categories)
            else:
                cbar = fig.colorbar(mappable, cax=cax, orientation=orientation)
                if "% change from median" in label:
                    formatter = PercentFormatter(xmax=100, decimals=0)
                    if orientation == 'vertical':
                        cbar.ax.yaxis.set_major_formatter(formatter)
                    else:
                        cbar.ax.xaxis.set_major_formatter(formatter)
            
            # Style colorbar
            cbar.set_label(label, size=style.get('ylabel_fontsize', 12))
            cbar.ax.tick_params(labelsize=style.get('ytick_fontsize', 10))

    # Improved tight layout application with error handling
    use_tight_layout = style.get('tight_layout', True)
    use_auto_adjust = style.get('auto_adjust', True)
    
    if use_tight_layout:
        try:
            # Calculate safe padding values
            pad = 1.0 if has_title else 0.5
            
            # Define safe rect bounds
            rect_left = base_adjustments['left'] - 0.02
            rect_bottom = base_adjustments['bottom'] - 0.02
            rect_right = base_adjustments['right'] + 0.02
            rect_top = base_adjustments['top'] + 0.02
            
            # Ensure bounds are within [0, 1]
            rect = [
                max(0.02, rect_left),
                max(0.02, rect_bottom), 
                min(0.98, rect_right),
                min(0.98, rect_top)
            ]
            
            # Apply tight layout with warning suppression
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.tight_layout(rect=rect, pad=pad)
                
        except Exception as e:
            if use_auto_adjust:
                # Fallback: Use manual subplot adjustment if tight_layout fails
                print(f"Layout automatically adjusted due to: {type(e).__name__}")
                fallback_adjustments = {
                    'left': max(0.08, base_adjustments['left']),
                    'right': min(0.92, base_adjustments['right']),
                    'top': min(0.92, base_adjustments['top']),
                    'bottom': max(0.12, base_adjustments['bottom'])
                }
                fig.subplots_adjust(**fallback_adjustments)
            else:
                print(f"Layout issue detected but auto-adjust disabled: {type(e).__name__}")
    else:
        print("Tight layout disabled by user settings")
    
    return fig, df_sub

def get_figure_as_base64(fig):
    """Convert matplotlib figure to base64 string for display in Dash"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_data = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return 'data:image/png;base64,' + img_data

def save_oakfig(df, config, output_dir):
    """Save just the .oakfig file (without saving PNG)"""
    style = config['style']
    
    # Get the subset of data we need to save
    valid_traces = [tr for tr in config['traces'] if tr.get('x') and tr.get('y')]
    if not valid_traces:
        df_sub = pd.DataFrame()
    else:
        cols = []
        for tr in valid_traces:
            if tr['x']: cols.append(tr['x'])
            if tr['y']: cols.append(tr['y'])
            if tr.get('color_by'): cols.append(tr['color_by'])
        df_sub = df[list(dict.fromkeys(cols))]
    
    # Create .oakfig file (zip of config.json and data.csv)
    base = f"{style['title'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    oak_path = os.path.join(output_dir, base + '.oakfig')
    
    with zipfile.ZipFile(oak_path, 'w') as zf:
        zf.writestr('config.json', json.dumps(config, indent=2))
        zf.writestr('data.csv', df_sub.to_csv(index=False))
    
    return oak_path

def _get_current_plot_type(tr):
    """Helper function to determine current plot type from trace config"""
    kind = tr.get('kind')
    mode = tr.get('mode', 'scatter')
    
    # Check if it's a specialized plot kind
    if kind:
        for pt in PLOT_TYPES:
            if pt['kind'] == kind:
                return pt['value']
    
    # Check basic modes
    for pt in PLOT_TYPES:
        if pt['kind'] is None and pt['mode'] == mode:
            return pt['value']
    
    # Default to scatter if nothing matches
    return 'scatter'

def _get_mode_and_kind_from_plot_type(plot_type_value):
    """Helper function to extract mode and kind from plot type selection"""
    for pt in PLOT_TYPES:
        if pt['value'] == plot_type_value:
            return pt['mode'], pt['kind']
    return 'scatter', None  # Default

def create_trace_panel(i, tr, df_columns):
    """Create a panel UI for a subplot trace"""
    opts = [{'label': c, 'value': c} for c in df_columns]
    # Select a background color based on the index (cycle through colors if more panels than colors)
    bg_color = SUBPLOT_BG_COLORS[i % len(SUBPLOT_BG_COLORS)]
    
    return html.Div([
        html.H5(f"Subplot {i+1}", className='section-header'),
        
        # Main fields in a 2-column grid
        html.Div([
            # Column 1, Row 1
            html.Div([
                html.Label('X Column', className='field-label required'),
                dcc.Dropdown(id={'type':'x','idx':i}, options=opts, value=tr['x']),
            ], className='field-container'),
            
            # Column 2, Row 1
            html.Div([
                html.Label('Y Column', className='field-label required'),
                dcc.Dropdown(id={'type':'y','idx':i}, options=opts, value=tr['y']),
            ], className='field-container'),
        ], className='grid-2col'),
        
        # Row 2
        html.Div([
            # Column 1, Row 2
            html.Div([
                html.Label('Legend Label', className='field-label'),
                dcc.Input(id={'type':'label','idx':i}, value=tr.get('label',''), placeholder='Uses Y column if blank'),
            ], className='field-container'),
            
            # Column 2, Row 2 - Combined Plot Type
            html.Div([
                html.Label('Plot Type', className='field-label'),
                dcc.Dropdown(
                    id={'type':'plot_type','idx':i}, 
                    options=[{'label': pt['label'], 'value': pt['value']} for pt in PLOT_TYPES],
                    value=_get_current_plot_type(tr),
                    placeholder='Select plot type'
                ),
            ], className='field-container'),
        ], className='grid-2col'),
        
        # Row 3
        html.Div([
            # Column 1, Row 3
            html.Div([
                html.Label('X Label', className='field-label'),
                dcc.Input(id={'type':'xlabel','idx':i}, value=tr.get('xlabel','')),
            ], className='field-container'),
            
            # Column 2, Row 3
            html.Div([
                html.Label('Y Label', className='field-label'),
                dcc.Input(id={'type':'ylabel','idx':i}, value=tr.get('ylabel','')),
            ], className='field-container'),
        ], className='grid-2col'),

        # Y-color-by-Col
        html.Div([
            html.Div([
                html.Label('Y-color-by-Col', className='field-label'),
                dcc.Dropdown(
                    id={'type':'color_by','idx':i}, 
                    options=[{'label': col, 'value': col} for col in df_columns],
                    value=tr.get('color_by'),
                    placeholder='None (select to color by column)',
                    clearable=True
                ),
            ], className='field-container'),
            # Column 2 - Diverging Scale Checkbox
            html.Div([
                html.Label('Use Diverging Color Scale', className='field-label'),
                dcc.Checklist(
                    id={'type':'use_diverging','idx':i},
                    options=[{'label': 'as % change from median', 'value': 'on'}],
                    value=['on'] if tr.get('use_diverging') else []
                ),
            ], className='field-container'),
        ], className='grid-2col'),

        # Position section
        html.H6('Position', className='section-header'),
        html.Div([
            # Column 1, Row 1
            html.Div([
                html.Label('Row', className='field-label'),
                dcc.Input(id={'type':'rw','idx':i}, type='number', value=tr['row'], min=1),
            ], className='field-container'),
            
            # Column 2, Row 1
            html.Div([
                html.Label('Col', className='field-label'),
                dcc.Input(id={'type':'cl','idx':i}, type='number', value=tr['col'], min=1),
            ], className='field-container'),
        ], className='grid-2col'),
        
        # Data Processing section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Data Processing', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'processing', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'processing', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Transform X', className='field-label'),
                        dcc.Dropdown(
                            id={'type':'transform_x','idx':i}, 
                            options=[{'label': t['label'], 'value': t['value']} for t in TRANSFORMS],
                            value=tr.get('transform_x'),
                            placeholder='No transformation',
                            clearable=True
                        ),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Transform Y', className='field-label'),
                        dcc.Dropdown(
                            id={'type':'transform_y','idx':i}, 
                            options=[{'label': t['label'], 'value': t['value']} for t in TRANSFORMS],
                            value=tr.get('transform_y'),
                            placeholder='No transformation',
                            clearable=True
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 2
                    html.Div([
                        html.Label('Group By Column', className='field-label'),
                        dcc.Dropdown(
                            id={'type':'group_by','idx':i}, 
                            options=[{'label': col, 'value': col} for col in df_columns],
                            value=tr.get('group_by'),
                            placeholder='No grouping',
                            clearable=True
                        ),
                    ], className='field-container'),
                    
                    # Column 2, Row 2
                    html.Div([
                        html.Label('Aggregation Function', className='field-label'),
                        dcc.Dropdown(
                            id={'type':'agg_function','idx':i}, 
                            options=[{'label': a['label'], 'value': a['value']} for a in AGG_FUNCTIONS],
                            value=tr.get('agg_function', 'mean'),
                            placeholder='Mean'
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Row 3 - Histogram specific settings
                html.Div([
                    # Column 1, Row 3
                    html.Div([
                        html.Label('Histogram Bins', className='field-label'),
                        dcc.Input(
                            id={'type':'bins','idx':i}, 
                            type='number', 
                            value=tr.get('bins', 20),
                            min=5, max=200, step=1,
                            placeholder='20'
                        ),
                    ], className='field-container'),
                    
                    # Column 2, Row 3 - placeholder for future histogram options
                    html.Div([
                        html.Label('Show KDE Overlay', className='field-label'),
                        dcc.Checklist(
                            id={'type':'kde','idx':i},
                            options=[{'label': 'Show KDE curve', 'value': 'on'}],
                            value=['on'] if tr.get('kde') else []
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'processing', 'idx': i}, 
            style={'display': 'none'}),
        ]),
        
        # Marker Settings section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Marker Settings', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'marker', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'marker', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Marker', className='field-label'),
                        dcc.Dropdown(id={'type':'marker','idx':i}, options=[{'label':m,'value':m} for m in ['o','s','^','x','D','*','+','.']],
                                    value=tr['marker']),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Marker Size', className='field-label'),
                        dcc.Input(id={'type':'msize','idx':i}, type='number', value=tr['marker_size']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Marker Color (special case with dropdown+input)
                html.Div([
                    html.Label('Marker Color', className='field-label'),
                    html.Div([
                        dcc.Dropdown(id={'type':'mcol_select','idx':i}, options=[{'label':c,'value':c} for c in CSS_COLORS],
                                    placeholder='Choose', style={'width': '50%'}),
                        dcc.Input(id={'type':'mcol','idx':i}, placeholder='Hex or raw', value=tr['marker_color'], 
                                style={'flex': 1, 'marginLeft': '5px'})
                    ], style={'display': 'flex', 'gap': '0.5rem'}),
                ], className='field-container'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'marker', 'idx': i}, 
            style={'display': 'none'}),
        ]),
        
        # Line Settings section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Line Settings', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'line', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'line', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Line Style', className='field-label'),
                        dcc.Dropdown(id={'type':'lstyle','idx':i}, options=[{'label':l,'value':l} for l in LINESTYLES], 
                                    value=tr['line_style']),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Line Width', className='field-label'),
                        dcc.Input(id={'type':'lwidth','idx':i}, type='number', value=tr['line_width']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Line Color (special case)
                html.Div([
                    html.Label('Line Color', className='field-label'),
                    html.Div([
                        dcc.Dropdown(id={'type':'lcol_select','idx':i}, options=[{'label':c,'value':c} for c in CSS_COLORS],
                                    placeholder='Choose', style={'width': '50%'}),
                        dcc.Input(id={'type':'lcol','idx':i}, placeholder='Hex or raw', value=tr['line_color'], 
                                style={'flex': 1, 'marginLeft': '5px'})
                    ], style={'display': 'flex', 'gap': '0.5rem'}),
                ], className='field-container'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'line', 'idx': i}, 
            style={'display': 'none'}),
        ]),
        
        # Axis Settings section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Axis Settings', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'axis', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'axis', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('X Ticks', className='field-label'),
                        dcc.Input(id={'type':'xt','idx':i}, value=','.join(map(str,tr['xticks'])) if tr['xticks'] else ''),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Y Ticks', className='field-label'),
                        dcc.Input(id={'type':'yt','idx':i}, value=','.join(map(str,tr['yticks'])) if tr['yticks'] else ''),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 2
                    html.Div([
                        html.Label('X Lim', className='field-label'),
                        dcc.Input(id={'type':'xlim','idx':i}, value=','.join(map(str,tr['xlim'])) if tr['xlim'] else ''),
                    ], className='field-container'),
                    
                    # Column 2, Row 2
                    html.Div([
                        html.Label('Y Lim', className='field-label'),
                        dcc.Input(id={'type':'ylim','idx':i}, value=','.join(map(str,tr['ylim'])) if tr['ylim'] else ''),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 3
                    html.Div([
                        html.Label('Tick Rotation', className='field-label'),
                        dcc.Input(id={'type':'trot','idx':i}, type='number', value=tr['tick_rotation']),
                    ], className='field-container'),
                ], className='grid-2col'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'axis', 'idx': i}, 
            style={'display': 'none'}),
        ]),
        
        # Grid Settings section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Grid Settings', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'grid', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'grid', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Show Grid?', className='field-label'),
                        dcc.Checklist(id={'type':'grid','idx':i}, options=[{'label':'Grid','value':'on'}],
                                    value=['on'] if tr['grid'] else []),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Grid Style', className='field-label'),
                        dcc.Dropdown(id={'type':'gs','idx':i}, options=[{'label':l,'value':l} for l in LINESTYLES], 
                                    value=tr['grid_style']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Grid Color (special case)
                html.Div([
                    html.Label('Grid Color', className='field-label'),
                    html.Div([
                        dcc.Dropdown(id={'type':'gcol_select','idx':i}, options=[{'label':c,'value':c} for c in CSS_COLORS],
                                    placeholder='Choose', style={'width': '50%'}),
                        dcc.Input(id={'type':'gcol','idx':i}, placeholder='Hex or raw', value=tr['grid_color'], 
                                style={'flex': 1, 'marginLeft': '5px'})
                    ], style={'display': 'flex', 'gap': '0.5rem'}),
                ], className='field-container'),
                
                html.Div([
                    html.Label('Grid Line Width', className='field-label'),
                    dcc.Input(id={'type':'gw','idx':i}, type='number', value=tr['grid_width']),
                ], className='field-container'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'grid', 'idx': i}, 
            style={'display': 'none'}),
        ]),
        
        # ← ENHANCED ADDITIONAL ELEMENTS SECTION WITH FULL ARROW STYLING
        # Additional Elements section - collapsible
        html.Div([
            # Collapsible header
            html.Div([
                html.H6('Additional Elements', className='section-header', style={'margin': '0'}),
                html.Button('▶', id={'type': 'toggle', 'section': 'elements', 'idx': i}, className='toggle-button')
            ], className='collapsible-header', id={'type': 'header', 'section': 'elements', 'idx': i}),
            
            # Collapsible content - initially collapsed
            html.Div([
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('VLine', className='field-label'),
                        dcc.Input(id={'type':'vl','idx':i}, value=tr['vline']),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('HLine', className='field-label'),
                        dcc.Input(id={'type':'hl','idx':i}, value=tr['hline']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Arrow Position
                html.Div([
                    html.Label('Arrow x,y,text', className='field-label'),
                    html.Div([
                        dcc.Input(id={'type':'ax','idx':i}, placeholder='x', value=tr['arrow_x'], style={'flex': 1}),
                        dcc.Input(id={'type':'ay','idx':i}, placeholder='y', value=tr['arrow_y'], style={'flex': 1}),
                        dcc.Input(id={'type':'at','idx':i}, placeholder='text', value=tr['arrow_text'], style={'flex': 2}),
                    ], style={'display': 'flex', 'gap': '0.5rem'}),
                ], className='field-container'),

                # Arrow Styling
                html.Div([
                    # Column 1 - Arrow Style
                    html.Div([
                        html.Label('Arrow Style', className='field-label'),
                        dcc.Dropdown(
                            id={'type':'arrow_style','idx':i}, 
                            options=[
                                {'label': 'Simple Right (->)', 'value': '->'},
                                {'label': 'Simple Left (<-)', 'value': '<-'},
                                {'label': 'Double (<->)', 'value': '<->'},
                                {'label': 'Bar Right (-|>)', 'value': '-|>'},
                                {'label': 'Bar Left (<|-)', 'value': '<|-'},
                                {'label': 'Bar Double (<|-|>)', 'value': '<|-|>'},
                                {'label': 'Simple', 'value': 'simple'},
                                {'label': 'Fancy', 'value': 'fancy'},
                            ],
                            value=tr.get('arrow_style', '->'),
                            placeholder='Arrow style'
                        ),
                    ], className='field-container'),
                    
                    # Column 2 - Arrow Font Size
                    html.Div([
                        html.Label('Arrow Font Size', className='field-label'),
                        dcc.Input(
                            id={'type':'arrow_fontsize','idx':i}, 
                            type='number', 
                            value=tr.get('arrow_fontsize', 10),
                            min=6, max=24, step=1,
                            placeholder='10'
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),

                # Arrow Color and Text Color
                html.Div([
                    # Column 1 - Arrow Color
                    html.Div([
                        html.Label('Arrow Color', className='field-label'),
                        html.Div([
                            dcc.Dropdown(
                                id={'type':'arrow_color_select','idx':i}, 
                                options=[{'label':c,'value':c} for c in CSS_COLORS],
                                placeholder='Choose', 
                                style={'width': '50%'}
                            ),
                            dcc.Input(
                                id={'type':'arrow_color','idx':i}, 
                                placeholder='Hex or raw', 
                                value=tr.get('arrow_color', ''), 
                                style={'flex': 1, 'marginLeft': '5px'}
                            )
                        ], style={'display': 'flex', 'gap': '0.5rem'}),
                    ], className='field-container'),
                    
                    # Column 2 - Text Color
                    html.Div([
                        html.Label('Text Color', className='field-label'),
                        html.Div([
                            dcc.Dropdown(
                                id={'type':'arrow_text_color_select','idx':i}, 
                                options=[{'label':c,'value':c} for c in CSS_COLORS],
                                placeholder='Choose', 
                                style={'width': '50%'}
                            ),
                            dcc.Input(
                                id={'type':'arrow_text_color','idx':i}, 
                                placeholder='Hex or raw', 
                                value=tr.get('arrow_text_color', ''), 
                                style={'flex': 1, 'marginLeft': '5px'}
                            )
                        ], style={'display': 'flex', 'gap': '0.5rem'}),
                    ], className='field-container'),
                ], className='grid-2col'),

                # Sync Option
                html.Div([
                    html.Div([
                        html.Label('Color Sync', className='field-label'),
                        dcc.Checklist(
                            id={'type':'arrow_sync_colors','idx':i},
                            options=[{'label': 'Sync text color with arrow color', 'value': 'sync'}],
                            value=['sync'] if tr.get('arrow_sync_colors', True) else []
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'elements', 'idx': i}, 
            style={'display': 'none'}),
        ]),

    ], className='subplot-panel', style={'backgroundColor': bg_color})

def simulate_ai_response(prompt, config):
    """
    Simulate an AI response by modifying the config based on keywords in the prompt.
    This is a placeholder that would be replaced with a real AI service in production.
    """
    modified_config = copy.deepcopy(config)
    prompt_lower = prompt.lower()
    
    # Just a simple modification for demo purposes
    if 'title' in prompt_lower:
        title_parts = prompt_lower.split('title')
        if len(title_parts) > 1:
            new_title = title_parts[1].strip()
            if new_title:
                modified_config['style']['title'] = new_title.capitalize()
    
    # Plot type modifications using the new unified system
    plot_type_mapping = {
        'bar chart': ('scatter', 'bar'),
        'bar plot': ('scatter', 'bar'),
        'histogram': ('scatter', 'hist'),
        'box plot': ('scatter', 'box'),
        'violin plot': ('scatter', 'violin'),
        'heatmap': ('scatter', 'heatmap'),
        'pivot heatmap': ('scatter', 'heatmap'),
        'pearson correlation': ('scatter', 'corr_pearson'),
        'correlation pearson': ('scatter', 'corr_pearson'),
        'spearman correlation': ('scatter', 'corr_spearman'),
        'correlation spearman': ('scatter', 'corr_spearman'),
        'correlation': ('scatter', 'corr_pearson'),  # Default to pearson
        'density': ('line', 'kde'),
        'kde': ('line', 'kde'),
        'scatter plot': ('scatter', None),
        'scatter': ('scatter', None),
        'line plot': ('line', None),
        'line': ('line', None),
    }
    
    for phrase, (mode, kind) in plot_type_mapping.items():
        if phrase in prompt_lower:
            for trace in modified_config['traces']:
                trace['mode'] = mode
                trace['kind'] = kind
            break
    
    # Transformation modifications
    transform_mapping = {
        'log transform': 'log',
        'log scale': 'log',
        'square root': 'sqrt',
        'sqrt': 'sqrt',
        'standardize': 'zscore',
        'z-score': 'zscore',
        'normalize': 'minmax',
        'scale': 'minmax',
    }
    
    for phrase, transform in transform_mapping.items():
        if phrase in prompt_lower:
            if 'x' in prompt_lower or 'horizontal' in prompt_lower:
                for trace in modified_config['traces']:
                    trace['transform_x'] = transform
            elif 'y' in prompt_lower or 'vertical' in prompt_lower:
                for trace in modified_config['traces']:
                    trace['transform_y'] = transform
            else:
                # Apply to both if not specified
                for trace in modified_config['traces']:
                    trace['transform_y'] = transform
            break
    
    # Color modifications - now these will use palette-appropriate colors
    if 'red' in prompt_lower:
        for trace in modified_config['traces']:
            trace['marker_color'] = 'red'  # Will resolve to palette's red-ish color
    elif 'blue' in prompt_lower:
        for trace in modified_config['traces']:
            trace['marker_color'] = 'blue'  # Will resolve to palette's blue-ish color
    elif 'green' in prompt_lower:
        for trace in modified_config['traces']:
            trace['marker_color'] = 'green'  # Will resolve to palette's green-ish color
    elif 'orange' in prompt_lower:
        for trace in modified_config['traces']:
            trace['marker_color'] = 'orange'  # Will resolve to palette's orange-ish color
    elif 'purple' in prompt_lower:
        for trace in modified_config['traces']:
            trace['marker_color'] = 'purple'  # Will resolve to palette's purple-ish color
    
    # Marker modifications
    marker_mapping = {
        'circle': 'o',
        'round': 'o',
        'square': 's',
        'triangle': '^',
        'diamond': 'D',
        'star': '*',
        'cross': 'x',
        'plus': '+',
    }
    
    for word, marker in marker_mapping.items():
        if word in prompt_lower:
            for trace in modified_config['traces']:
                trace['marker'] = marker
            break
    
    # Return the modified config
    return modified_config

def ai_assist_with_plot_config(prompt, config):
    """
    Use an AI service to modify the plot configuration based on the user's prompt.
    """
    try:
        # For demo purposes, we'll use the simulation function
        modified_config = simulate_ai_response(prompt, config)
        return modified_config
        
    except Exception as e:
        print(f"AI assistance error: {str(e)}")
        return config

def find_available_port(start=8051, end=8100):
    """Find an available port in the given range"""
    import socket
    for port in range(start, end):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        result = sock.connect_ex(('127.0.0.1', port))
        sock.close()
        if result != 0:  # Port is available
            return port
    # If no port found in range, use a high random port
    import random
    return random.randint(8101, 9000)

def launch_dashboard(df, config=None, output_dir=None, port=8050):
    """
    Launch interactive dashboard for creating plots with seaborn
    
    Parameters:
    - df: pandas DataFrame with the data to visualize
    - config: dict with 'style' and 'traces' keys (optional, uses defaults if not provided)
    - output_dir: directory to save .oakfig files (optional, uses current dir if not provided)
    - port: port to run the dashboard on (optional, auto-finds an open port if not provided)
    """
    # Use provided config or create default
    if config is None:
        config = {
            'style': DEFAULT_STYLE.copy(),
            'traces': [DEFAULT_TRACE.copy()]
        }
    
    # Use provided output dir or current directory
    if output_dir is None:
        output_dir = os.getcwd()
    
    # Find an available port if not specified or the given one is in use
    if port is None:
        port = find_available_port()
    
    # Initialize Dash app with Bootstrap if available
    if has_dbc:
        app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    else:
        app = dash.Dash(__name__)

    # Add custom CSS for improved layout
    app.index_string = '''
    <!DOCTYPE html>
    <html>
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Wora_Seaborn</title>
            {%css%}
            <style>
                /* Grid layout for form fields */
                .grid-2col {
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 10px;
                    margin-bottom: 10px;
                }
                
                /* Field container */
                .field-container {
                    display: flex;
                    flex-direction: column;
                    margin-bottom: 10px;
                }
                
                /* Label styling */
                .field-label {
                    font-weight: 500;
                    margin-bottom: 3px;
                }
                
                /* Required field indicator */
                .required:after {
                    content: " *";
                    color: red;
                }
                
                /* Section headers */
                .section-header {
                    font-weight: bold;
                    margin: 12px 0 8px 0;
                    color: #333;
                    border-bottom: 1px solid #ddd;
                    padding-bottom: 4px;
                }
                
                /* Action buttons */
                .action-button {
                    padding: 12px 15px;
                    font-size: 16px;
                    font-weight: bold;
                    cursor: pointer;
                    border-radius: 5px;
                    border: 1px solid #aaa;
                }
                
                /* Subplot panel */
                .subplot-panel {
                    border: 1px solid #ccc;
                    padding: 12px;
                    margin-bottom: 15px;
                    border-radius: 5px;
                }
                
                /* Collapsible sections */
                .collapsible-header {
                    display: flex;
                    align-items: center;
                    cursor: pointer;
                    padding: 8px 0;
                    border-bottom: 1px solid #ddd;
                }
                
                .collapsible-header h6 {
                    margin: 0;
                    flex: 1;
                }
                
                .toggle-button {
                    background: none;
                    border: none;
                    cursor: pointer;
                    font-size: 14px;
                }
                
                .collapsible-content {
                    padding-top: 10px;
                }
                
                /* JSON Editor styling */
                .json-editor {
                    width: 100%;
                    height: 60vh;
                    font-family: monospace;
                    padding: 10px;
                    border: 1px solid #ccc;
                    border-radius: 5px;
                    resize: vertical;
                }
                
                /* AI Button */
                .ai-button {
                    padding: 12px 15px;
                    font-size: 16px;
                    font-weight: bold;
                    cursor: pointer;
                    border-radius: 5px;
                    border: 1px solid #aaa;
                    background-color: #f9e6ff;
                    margin-bottom: 15px;
                }
            </style>
        </head>
        <body>
            {%app_entry%}
            <footer>
                {%config%}
                {%scripts%}
                {%renderer%}
            </footer>
        </body>
    </html>
    '''

    color_datalist = html.Datalist(
        id='color-options',
        children=[html.Option(value=c) for c in CSS_COLORS]
    )

    # Create the modal for AI prompt input
    ai_modal = None
    if has_dbc:
        ai_modal = dbc.Modal(
            id='ai-modal',
            children=[
                dbc.ModalHeader("AI Assistance for Plot Configuration"),
                dbc.ModalBody([
                    html.P("Describe what type of plot or modifications you want:"),
                    dcc.Textarea(id='ai-prompt', style={'width': '100%', 'height': '150px'})
                ]),
                dbc.ModalFooter([
                    dbc.Button('Submit', id='ai-submit', className='ml-auto'),
                    dbc.Button('Cancel', id='ai-cancel')
                ])
            ],
            is_open=False,
        )
    else:
        # Simple fallback if dash-bootstrap-components not available
        ai_modal = html.Div(
            id='ai-modal',
            style={'display': 'none', 'position': 'fixed', 'top': '50%', 'left': '50%', 
                  'transform': 'translate(-50%, -50%)', 'backgroundColor': 'white',
                  'padding': '20px', 'border': '1px solid #ccc', 'zIndex': 1000},
            children=[
                html.H3("AI Assistance for Plot Configuration"),
                html.P("Describe what type of plot or modifications you want:"),
                dcc.Textarea(id='ai-prompt', style={'width': '100%', 'height': '150px'}),
                html.Div(style={'display': 'flex', 'justifyContent': 'flex-end', 'marginTop': '15px'}, children=[
                    html.Button('Cancel', id='ai-cancel', style={'marginRight': '10px'}),
                    html.Button('Submit', id='ai-submit')
                ])
            ]
        )

    # Prepare the first trace panel
    panel = create_trace_panel(0, config['traces'][0] if config['traces'] else DEFAULT_TRACE.copy(), df.columns)

    app.layout = html.Div(style={'display':'flex'}, children=[
        html.Div(style={'width':'40%','overflowY':'auto','height':'95vh','padding':'15px'}, children=[
            # Action buttons at the top
            html.Div(style={'display': 'flex', 'justifyContent': 'space-between', 'marginBottom': '15px'}, children=[
                html.Button('🔄 Replot', id='replot', className='action-button', 
                           style={'flex': '1', 'marginRight': '10px', 'fontSize': '16px', 'backgroundColor': '#e6f2ff'}),
                html.Button('💾 Save', id='save_oakfig', className='action-button', 
                           style={'flex': '1', 'marginLeft': '10px', 'fontSize': '16px', 'backgroundColor': '#e6fff2'}),
            ]),
            
            # Status messages area
            html.Div(id='status_msg', style={'color': 'green', 'marginTop': '15px'}),
            html.Div(id='err', style={'color': 'red', 'whiteSpace': 'pre-wrap', 'marginTop': '10px'}),
            
            # Simple toggle for UI/JSON mode
            html.Div(style={'marginBottom': '15px'}, children=[
                html.Label('Edit Mode: ', style={'fontWeight': 'bold', 'marginRight': '10px'}),
                dcc.RadioItems(
                    id='ui-json-toggle',
                    options=[
                        {'label': ' GUI', 'value': 'gui'},
                        {'label': ' JSON', 'value': 'json'}
                    ],
                    value='gui',
                    inline=True,
                    labelStyle={'marginRight': '15px', 'cursor': 'pointer'}
                )
            ]),
            
            # AI Assistant button 
            html.Button('🤖 AI Assist', id='ai-assist', className='ai-button', 
                       style={'display': 'none', 'width': '100%'}),
            
            # AI Modal
            ai_modal,
            
            # Container for GUI controls
            html.Div(id='gui-container', children=[
                # Global Settings section
                html.H4('Global Settings', className='section-header'),
                
                # Global settings in a 2-column grid
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Title', className='field-label required'),
                        dcc.Input(id='title', value=config['style']['title']),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Palette', className='field-label'),
                        dcc.Dropdown(id='palette', options=[{'label':p,'value':p} for p in PALETTES], 
                                    value=config['style']['palette']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 2
                    html.Div([
                        html.Label('Legend Position', className='field-label'),
                        dcc.Dropdown(id='legend_pos', options=[{'label':l,'value':l} for l in LEG_POS], 
                                    value=config['style']['legend_pos']),
                    ], className='field-container'),
                    
                    # Column 2, Row 2
                    html.Div([
                        html.Label('Fig Width', className='field-label required'),
                        dcc.Input(id='fw', type='number', value=config['style']['fig_width']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 3
                    html.Div([
                        html.Label('Fig Height', className='field-label required'),
                        dcc.Input(id='fh', type='number', value=config['style']['fig_height']),
                    ], className='field-container'),
                    
                    # Column 2, Row 3
                    html.Div([
                        html.Label('Title Font Size', className='field-label'),
                        dcc.Input(id='title_fontsize', type='number', value=config['style']['title_fontsize']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Font Settings section
                html.H5('Font Settings', className='section-header'),
                
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('X Label Font Size', className='field-label'),
                        dcc.Input(id='xlabel_fontsize', type='number', value=config['style']['xlabel_fontsize']),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Y Label Font Size', className='field-label'),
                        dcc.Input(id='ylabel_fontsize', type='number', value=config['style']['ylabel_fontsize']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 2
                    html.Div([
                        html.Label('X Tick Font Size', className='field-label'),
                        dcc.Input(id='xtick_fontsize', type='number', value=config['style']['xtick_fontsize']),
                    ], className='field-container'),
                    
                    # Column 2, Row 2
                    html.Div([
                        html.Label('Y Tick Font Size', className='field-label'),
                        dcc.Input(id='ytick_fontsize', type='number', value=config['style']['ytick_fontsize']),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                # Legend Settings section
                html.H5('Legend Settings', className='section-header'),
                
                html.Div([
                    # Column 1, Row 1
                    html.Div([
                        html.Label('Legend Font Size', className='field-label'),
                        dcc.Input(id='legend_fontsize', type='number', value=config['style'].get('legend_fontsize', 10)),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Legend Padding', className='field-label'),
                        dcc.Input(id='legend_padding', type='number', value=config['style'].get('legend_padding', 5)),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 3
                    html.Div([
                        html.Label('Legend Margin', className='field-label'),
                        dcc.Input(id='legend_margin', type='number', step="0.01", value=config['style'].get('legend_margin', 0.15)),
                    ], className='field-container'),
                    
                    # Column 2, Row 3 - Layout Options
                    html.Div([
                        html.Label('Layout Options', className='field-label'),
                        dcc.Checklist(
                            id='layout_options',
                            options=[
                                {'label': 'Auto-adjust layout', 'value': 'tight_layout'},
                                {'label': 'Manual fallback', 'value': 'auto_adjust'}
                            ],
                            value=[
                                'tight_layout' if config['style'].get('tight_layout', True) else '',
                                'auto_adjust' if config['style'].get('auto_adjust', True) else ''
                            ],
                            inline=False
                        ),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Hr(),
                color_datalist,
                
                # Subplots section
                html.H5('Subplots', className='section-header'),
                
                # Start with just one subplot panel
                html.Div(id='panels', children=[panel]),
                
                # Add Subplot button
                html.Button('➕ Add Subplot', id='add_subplot', className='action-button', 
                           style={'marginTop': '15px', 'width': '100%', 'backgroundColor': '#f0f0f0', 'fontSize': '16px'}),
            ]),
            
            # JSON Editor
            dcc.Textarea(
                id='json-editor',
                className='json-editor',
                value=json.dumps(config, indent=2),
                style={'display': 'none'}
            ),
        ]),
        
        html.Div(style={'width':'60%','padding':'10px'}, children=[
            html.Img(id='plot', style={'width':'100%'})
        ]),
        
        # Store the current config to use for saving
        dcc.Store(id='current_config')
    ])

    # Toggle between GUI and JSON mode
    @app.callback(
        [Output('gui-container', 'style'),
         Output('json-editor', 'style'),
         Output('ai-assist', 'style'),
         Output('json-editor', 'value')],
        [Input('ui-json-toggle', 'value'),
         Input('current_config', 'data')]
    )
    def toggle_ui_mode(toggle_value, current_config):
        if toggle_value == 'json':
            # Update JSON editor when switching to JSON mode
            json_str = json.dumps(current_config if current_config else config, indent=2)
            return {'display': 'none'}, {'display': 'block'}, {'display': 'block', 'width': '100%'}, json_str
        else:
            return {'display': 'block'}, {'display': 'none'}, {'display': 'none'}, dash.no_update

    # Handle AI assist button click - open modal
    @app.callback(
        Output('ai-modal', 'is_open' if has_dbc else 'style'),
        [Input('ai-assist', 'n_clicks'),
         Input('ai-submit', 'n_clicks'),
         Input('ai-cancel', 'n_clicks')],
        [State('ai-modal', 'is_open' if has_dbc else 'style')]
    )
    def toggle_ai_modal(assist_clicks, submit_clicks, cancel_clicks, is_open):
        ctx_msg = ctx.triggered_id if ctx.triggered else None
        
        if has_dbc:
            # For dbc.Modal
            if ctx_msg == 'ai-assist':
                return True
            elif ctx_msg in ['ai-submit', 'ai-cancel']:
                return False
            return is_open
        else:
            # For custom modal
            visible_style = {'display': 'block', 'position': 'fixed', 'top': '50%', 'left': '50%', 
                           'transform': 'translate(-50%, -50%)', 'backgroundColor': 'white',
                           'padding': '20px', 'border': '1px solid #ccc', 'zIndex': 1000}
            hidden_style = {'display': 'none'}
            
            if ctx_msg == 'ai-assist':
                return visible_style
            elif ctx_msg in ['ai-submit', 'ai-cancel']:
                return hidden_style
            return is_open

    # Process AI assistance request
    @app.callback(
        [Output('json-editor', 'value', allow_duplicate=True),
         Output('status_msg', 'children', allow_duplicate=True)],
        Input('ai-submit', 'n_clicks'),
        [State('ai-prompt', 'value'),
         State('json-editor', 'value')],
        prevent_initial_call=True
    )
    def process_ai_request(n_clicks, prompt, current_json):
        if not n_clicks or not prompt:
            return dash.no_update, dash.no_update
        
        try:
            # Parse current JSON
            current_config = json.loads(current_json)
            
            # Get AI assistance
            modified_config = ai_assist_with_plot_config(prompt, current_config)
            
            # Return the modified JSON
            return json.dumps(modified_config, indent=2), f"AI assistance applied: {prompt}"
                
        except Exception as e:
            return current_json, f"Error processing AI request: {str(e)}"

    # callbacks for adding panels, syncing color picks...
    @app.callback(
        Output('panels', 'children'),
        Input('add_subplot', 'n_clicks'),
        State('panels', 'children')
    )
    def update_panels(add_click, current_panels):
        if not ctx.triggered:
            return dash.no_update
        tr = {**DEFAULT_TRACE}
        tr['row'], tr['col'] = 1, len(current_panels)+1
        return current_panels + [create_trace_panel(len(current_panels), tr, df.columns)]

    # ← ENHANCED COLOR SYNC CALLBACKS WITH ARROW SUPPORT
    @app.callback(Output({'type':'mcol','idx':MATCH},'value'),
                  Input({'type':'mcol_select','idx':MATCH},'value'))
    def sync_mcol(v): return v or ''
    
    @app.callback(Output({'type':'lcol','idx':MATCH},'value'),
                  Input({'type':'lcol_select','idx':MATCH},'value'))
    def sync_lcol(v): return v or ''
    
    @app.callback(Output({'type':'gcol','idx':MATCH},'value'),
                  Input({'type':'gcol_select','idx':MATCH},'value'))
    def sync_gcol(v): return v or ''

    # Arrow color sync callbacks
    @app.callback(Output({'type':'arrow_color','idx':MATCH},'value'),
                  Input({'type':'arrow_color_select','idx':MATCH},'value'))
    def sync_arrow_color(v): return v or ''

    # Arrow text color sync
    @app.callback(Output({'type':'arrow_text_color','idx':MATCH},'value'),
                  Input({'type':'arrow_text_color_select','idx':MATCH},'value'))
    def sync_arrow_text_color(v): return v or ''

    # Sync text color with arrow color when sync is enabled
    @app.callback(
        Output({'type':'arrow_text_color','idx':MATCH},'value', allow_duplicate=True),
        [Input({'type':'arrow_color','idx':MATCH},'value'),
         Input({'type':'arrow_sync_colors','idx':MATCH},'value')],
        prevent_initial_call=True
    )
    def sync_arrow_colors(arrow_color, sync_enabled):
        if sync_enabled and 'sync' in sync_enabled:
            return arrow_color or ''
        return dash.no_update

    # Add callback for saving .oakfig files
    @app.callback(
        [Output('status_msg', 'children')],
        Input('save_oakfig', 'n_clicks'),
        [State('current_config', 'data')]
    )
    def save_oakfig_file(n_clicks, config):
        if not n_clicks or not config:
            return [dash.no_update]
        
        try:
            # Save the .oakfig file
            oak_path = save_oakfig(df, config, output_dir)
            return [f"Saved to {os.path.basename(oak_path)}"]
        except Exception as e:
            return [f"Error saving: {str(e)}"]

    # ← ENHANCED MAIN UPDATE CALLBACK WITH ARROW SUPPORT
    @app.callback(
            [Output('plot', 'src'), 
            Output('current_config', 'data'),
            Output('err', 'children')],
            Input('replot', 'n_clicks'),
            [State('ui-json-toggle', 'value'),
             State('json-editor', 'value'),
             # GUI form states for original form
             State('title', 'value'), State('palette', 'value'), State('legend_pos', 'value'),
             State('fw', 'value'), State('fh', 'value'),
             State('title_fontsize', 'value'), State('xlabel_fontsize', 'value'), State('ylabel_fontsize', 'value'),
             State('xtick_fontsize', 'value'), State('ytick_fontsize', 'value'),
             State('legend_fontsize', 'value'), State('legend_padding', 'value'), State('legend_margin', 'value'),
             State('layout_options', 'value'),  # ← NEW: Layout options
             State({'type': 'x', 'idx': ALL}, 'value'), State({'type': 'y', 'idx': ALL}, 'value'),
             State({'type': 'color_by', 'idx': ALL}, 'value'),
             State({'type': 'use_diverging', 'idx': ALL}, 'value'),  
             State({'type': 'label', 'idx': ALL}, 'value'), State({'type': 'xlabel', 'idx': ALL}, 'value'),
             State({'type': 'ylabel', 'idx': ALL}, 'value'), 
             State({'type': 'plot_type', 'idx': ALL}, 'value'),  # Combined plot type
             # Data processing parameters
             State({'type': 'transform_x', 'idx': ALL}, 'value'), State({'type': 'transform_y', 'idx': ALL}, 'value'),
             State({'type': 'group_by', 'idx': ALL}, 'value'), State({'type': 'agg_function', 'idx': ALL}, 'value'),
             State({'type': 'bins', 'idx': ALL}, 'value'), State({'type': 'kde', 'idx': ALL}, 'value'),
             # Styling parameters
             State({'type': 'marker', 'idx': ALL}, 'value'), State({'type': 'mcol', 'idx': ALL}, 'value'),
             State({'type': 'msize', 'idx': ALL}, 'value'), State({'type': 'lstyle', 'idx': ALL}, 'value'),
             State({'type': 'lcol', 'idx': ALL}, 'value'), State({'type': 'lwidth', 'idx': ALL}, 'value'),
             State({'type': 'xt', 'idx': ALL}, 'value'), State({'type': 'yt', 'idx': ALL}, 'value'),
             State({'type': 'trot', 'idx': ALL}, 'value'), State({'type': 'xlim', 'idx': ALL}, 'value'),
             State({'type': 'ylim', 'idx': ALL}, 'value'), State({'type': 'grid', 'idx': ALL}, 'value'),
             State({'type': 'gs', 'idx': ALL}, 'value'), State({'type': 'gcol', 'idx': ALL}, 'value'),
             State({'type': 'gw', 'idx': ALL}, 'value'), State({'type': 'vl', 'idx': ALL}, 'value'),
             State({'type': 'hl', 'idx': ALL}, 'value'), State({'type': 'ax', 'idx': ALL}, 'value'),
             State({'type': 'ay', 'idx': ALL}, 'value'), State({'type': 'at', 'idx': ALL}, 'value'),
             # ← NEW ARROW STYLING STATES
             State({'type': 'arrow_style', 'idx': ALL}, 'value'), 
             State({'type': 'arrow_color', 'idx': ALL}, 'value'),
             State({'type': 'arrow_text_color', 'idx': ALL}, 'value'),
             State({'type': 'arrow_sync_colors', 'idx': ALL}, 'value'),
             State({'type': 'arrow_fontsize', 'idx': ALL}, 'value'),
             # Position
             State({'type': 'rw', 'idx': ALL}, 'value'), State({'type': 'cl', 'idx': ALL}, 'value')]
        )
    
    def update_plot(n, toggle_value, json_editor_value, title, palette, legend_pos, fw, fh,
                    title_fs, xlabel_fs, ylabel_fs, xtick_fs, ytick_fs,
                    legend_fs, legend_pad, legend_margin, layout_options,  # ← NEW PARAM
                    xs, ys, color_bys, use_divergings, labels, xlabels, ylabels, plot_types,
                    transform_xs, transform_ys, group_bys, agg_functions, bins_list, kde_list,
                    markers, mcols, msizes, lstyles, lcols, lwidths, xts, yts, trots, xlims, ylims,
                    grids, gss, gcols, gws, vls, hls, axs, ays, ats, 
                    arrow_styles, arrow_colors, arrow_text_colors, arrow_sync_colors, arrow_fontsizes,  # ← NEW PARAMS
                    rws, cls):
        if not ctx.triggered:
            return dash.no_update, dash.no_update, dash.no_update
            
        try:
            # Check if we're in JSON mode or GUI mode
            is_json_mode = (toggle_value == 'json')
            
            if is_json_mode:
                # Parse the JSON from the editor
                try:
                    new_config = json.loads(json_editor_value)
                except json.JSONDecodeError as e:
                    return dash.no_update, dash.no_update, f"JSON Error: {str(e)}"
            else:
                style = {
                    'title': title, 'palette': palette, 'legend_pos': legend_pos,
                    'fig_width': fw, 'fig_height': fh,
                    'title_fontsize': title_fs, 'xlabel_fontsize': xlabel_fs,
                    'ylabel_fontsize': ylabel_fs, 'xtick_fontsize': xtick_fs,
                    'ytick_fontsize': ytick_fs,
                    'legend_fontsize': legend_fs, 'legend_padding': legend_pad, 'legend_margin': legend_margin,
                    'tight_layout': 'tight_layout' in (layout_options or []),
                    'auto_adjust': 'auto_adjust' in (layout_options or [])
                }
                traces = []
                for i in range(len(xs)):
                    # Get mode and kind from plot type selection
                    plot_type = plot_types[i] if i < len(plot_types) and plot_types[i] else 'scatter'
                    mode, kind = _get_mode_and_kind_from_plot_type(plot_type)
                    
                    tr = {**DEFAULT_TRACE}
                    tr.update(
                        x=xs[i], y=ys[i], label=labels[i],
                        color_by=color_bys[i] if color_bys[i] else None,
                        use_diverging=bool(use_divergings[i]),
                        xlabel=xlabels[i], ylabel=ylabels[i],
                        mode=mode,  # Set from plot type
                        kind=kind,  # Set from plot type
                        # Data processing parameters
                        transform_x=transform_xs[i] if i < len(transform_xs) else None,
                        transform_y=transform_ys[i] if i < len(transform_ys) else None,
                        group_by=group_bys[i] if i < len(group_bys) and group_bys[i] else None,
                        agg_function=agg_functions[i] if i < len(agg_functions) and agg_functions[i] else 'mean',
                        bins=bins_list[i] if i < len(bins_list) and bins_list[i] else 20,
                        kde=bool(kde_list[i]) if i < len(kde_list) and kde_list[i] else False,
                        # Styling parameters
                        marker=markers[i] if i < len(markers) and markers[i] else 'o',
                        marker_color=mcols[i] if i < len(mcols) else None,
                        marker_size=msizes[i] if i < len(msizes) and msizes[i] else 50,
                        line_style=lstyles[i] if i < len(lstyles) and lstyles[i] else '-',
                        line_color=lcols[i] if i < len(lcols) else None,
                        line_width=lwidths[i] if i < len(lwidths) and lwidths[i] else 2,
                        xticks=[float(v) for v in xts[i].split(',')] if i < len(xts) and xts[i] else [],
                        yticks=[float(v) for v in yts[i].split(',')] if i < len(yts) and yts[i] else [],
                        tick_rotation=trots[i] if i < len(trots) and trots[i] else 45,
                        xlim=[float(v) for v in xlims[i].split(',')] if i < len(xlims) and xlims[i] else [],
                        ylim=[float(v) for v in ylims[i].split(',')] if i < len(ylims) and ylims[i] else [],
                        grid=bool(grids[i]) if i < len(grids) and grids[i] else False,
                        grid_style=gss[i] if i < len(gss) and gss[i] else '--',
                        grid_color=gcols[i] if i < len(gcols) else '#cccccc',
                        grid_width=gws[i] if i < len(gws) and gws[i] else 1,
                        vline=float(vls[i]) if i < len(vls) and vls[i] else None,
                        hline=float(hls[i]) if i < len(hls) and hls[i] else None,
                        arrow_x=float(axs[i]) if i < len(axs) and axs[i] else None,
                        arrow_y=float(ays[i]) if i < len(ays) and ays[i] else None,
                        arrow_text=ats[i] if i < len(ats) else None,
                        # ← NEW ARROW STYLING PARAMETERS
                        arrow_style=arrow_styles[i] if i < len(arrow_styles) and arrow_styles[i] else '->',
                        arrow_color=arrow_colors[i] if i < len(arrow_colors) and arrow_colors[i] else None,
                        arrow_text_color=arrow_text_colors[i] if i < len(arrow_text_colors) and arrow_text_colors[i] else None,
                        arrow_sync_colors=bool(arrow_sync_colors[i]) if i < len(arrow_sync_colors) and arrow_sync_colors[i] else True,
                        arrow_fontsize=arrow_fontsizes[i] if i < len(arrow_fontsizes) and arrow_fontsizes[i] else 10,
                        # Position
                        row=int(rws[i]) if i < len(rws) and rws[i] else 1,
                        col=int(cls[i]) if i < len(cls) and cls[i] else 1
                    )
                    traces.append(tr)

                new_config = {'style': style, 'traces': traces}
            
            # Create the plot but don't save files
            fig, _ = create_plot(df, new_config)
            
            # Convert figure to base64 for display
            img_src = get_figure_as_base64(fig)
            
            return img_src, new_config, ''
        except Exception as e:
            return dash.no_update, dash.no_update, traceback.format_exc()

    # Toggle collapsible sections
    @app.callback(
        [Output({'type': 'content', 'section': MATCH, 'idx': MATCH}, 'style'),
         Output({'type': 'toggle', 'section': MATCH, 'idx': MATCH}, 'children')],
        Input({'type': 'header', 'section': MATCH, 'idx': MATCH}, 'n_clicks'),
        [State({'type': 'content', 'section': MATCH, 'idx': MATCH}, 'style'),
         State({'type': 'toggle', 'section': MATCH, 'idx': MATCH}, 'children')]
    )
    def toggle_section(n_clicks, current_style, current_toggle):
        if not n_clicks:
            return dash.no_update, dash.no_update
        
        # Toggle display between 'none' and 'block'
        is_visible = current_style.get('display') != 'none'
        new_display = 'none' if is_visible else 'block'
        new_icon = '▶' if is_visible else '▼'  # Arrow pointing right when collapsed, down when expanded
        
        return {'display': new_display}, new_icon

    app.title = 'Wora_Seaborn'
    app.run(debug=True, port=port)

if __name__ == '__main__':
    #from sklearn.datasets import load_iris
    #iris = load_iris(as_frame=True)
    #df = iris.frame

    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    
    # Add derived features for more interesting plots
    df['price_per_room'] = df['MedHouseVal'] / df['AveRooms']
    df['income_category'] = pd.cut(df['MedInc'], bins=5, labels=['Low', 'Lower-Mid', 'Mid', 'Upper-Mid', 'High'])
    df['coastal'] = (df['Longitude'] < -121.5).astype(int)

    config = {
        'style': {**DEFAULT_STYLE},
        'traces': [
            # Initialize with a default trace but without setting x and y columns yet
            {**DEFAULT_TRACE, 'label':'Subplot 1'}
        ]
    }
    launch_dashboard(df, config, os.getcwd())