"""
Configuration Module for Wora Seaborn
Contains default settings, constants, and configuration utilities
"""

import matplotlib.colors as mcolors
from collections import defaultdict
import seaborn as sns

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

MODES = ['scatter', 'line', 'scatter+line']
LINESTYLES = ['-', '--', '-.', ':']
LEG_POS = ['right', 'bottom']
PALETTES = ['deep', 'muted', 'pastel', 'bright', 'dark', 'colorblind']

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
    'legend_fontsize': 10,    
    'legend_padding': 5,      
    'legend_margin': 0.15     
}

DEFAULT_TRACE = {
    'x': None, 'y': None, 'label': None,
    'color_by': None,  
    'use_diverging': False,
    'mode': 'scatter',
    'marker': 'o', 'marker_color': None, 'marker_size': 50,
    'line_style': '-', 'line_color': None, 'line_width': 2,
    'xticks': [], 'yticks': [], 'tick_rotation': 45,
    'xlim': [], 'ylim': [],
    'grid': False, 'grid_style': '--', 'grid_color': '#cccccc', 'grid_width': 1,
    'vline': None, 'hline': None,
    'arrow_x': None, 'arrow_y': None, 'arrow_text': None,
    'row': 1, 'col': 1,
    'xlabel': None, 'ylabel': None
}

def resolve_color(color, palette_name):
    """Convert color names, hex values or palette indices to usable colors"""
    if not color or str(color).strip() == '':
        return None
    if str(color).startswith('#') or color in CSS_COLORS:
        return color
    try:
        pal = sns.color_palette(palette_name)
        idx = int(color)
        if 0 <= idx < len(pal):
            return pal[idx]
    except Exception:
        pass
    return color

def create_default_config():
    """Create a fresh default configuration"""
    return {
        'style': DEFAULT_STYLE.copy(),
        'traces': [DEFAULT_TRACE.copy()]
    }

def parse_input_list(input_str, convert_type=float):
    """Parse comma-separated string into a list of values"""
    if not input_str:
        return []
    try:
        return [convert_type(v.strip()) for v in input_str.split(',') if v.strip()]
    except Exception:
        return []
