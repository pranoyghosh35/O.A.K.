"""
AI Assistant Module for Wora Seaborn
Handles natural language processing to modify plot configurations
"""

import copy
import json
from config_module import CSS_COLORS

def simulate_ai_response(prompt, config):
    """
    Simulate an AI response by modifying the config based on keywords in the prompt.
    This is a placeholder that would be replaced with a real AI service in production.
    """
    modified_config = copy.deepcopy(config)
    prompt_lower = prompt.lower()
    
    # Process different plot type requests
    plot_types = {
        'bar': {'kind': 'bar'},
        'histogram': {'kind': 'hist', 'bins': 20},
        'box': {'kind': 'box'},
        'violin': {'kind': 'violin'},
        'kde': {'kind': 'kde'},
        'heatmap': {'kind': 'heatmap'},
        'scatter': {'mode': 'scatter', 'kind': None},
        'line': {'mode': 'line', 'kind': None},
        'scatter+line': {'mode': 'scatter+line', 'kind': None}
    }
    
    # Check for plot type keywords
    for plot_type, settings in plot_types.items():
        if plot_type in prompt_lower:
            if not modified_config.get('traces'):
                modified_config['traces'] = [DEFAULT_TRACE.copy()]
            
            for trace in modified_config['traces']:
                for key, value in settings.items():
                    trace[key] = value
    
    # Check for color customization
    if 'color' in prompt_lower:
        # Color palette changes
        palettes = {
            'blue': 'Blues', 'green': 'Greens', 'red': 'Reds',
            'purple': 'Purples', 'orange': 'Oranges', 'gray': 'Greys',
            'rainbow': 'rainbow', 'colorful': 'husl', 'pastel': 'pastel'
        }
        
        for color_name, palette_name in palettes.items():
            if color_name in prompt_lower:
                modified_config['style']['palette'] = palette_name
                break
        
        # Specific trace color changes
        if 'marker color' in prompt_lower or 'point color' in prompt_lower:
            colors = [c for c in CSS_COLORS if c in prompt_lower]
            if colors and modified_config.get('traces'):
                for trace in modified_config['traces']:
                    trace['marker_color'] = colors[0]
        
        if 'line color' in prompt_lower:
            colors = [c for c in CSS_COLORS if c in prompt_lower]
            if colors and modified_config.get('traces'):
                for trace in modified_config['traces']:
                    trace['line_color'] = colors[0]
    
    # Figure size adjustments
    if 'size' in prompt_lower:
        if 'larger' in prompt_lower or 'bigger' in prompt_lower:
            modified_config['style']['fig_width'] = modified_config['style'].get('fig_width', 12) * 1.5
            modified_config['style']['fig_height'] = modified_config['style'].get('fig_height', 6) * 1.5
        elif 'smaller' in prompt_lower:
            modified_config['style']['fig_width'] = modified_config['style'].get('fig_width', 12) * 0.7
            modified_config['style']['fig_height'] = modified_config['style'].get('fig_height', 6) * 0.7
        elif 'wide' in prompt_lower:
            modified_config['style']['fig_width'] = modified_config['style'].get('fig_width', 12) * 1.5
        elif 'tall' in prompt_lower:
            modified_config['style']['fig_height'] = modified_config['style'].get('fig_height', 6) * 1.5
    
    # Title adjustments
    if 'title' in prompt_lower:
        # Try to extract a title from the prompt
        words_after_title = prompt_lower.split('title')[1].strip()
        if words_after_title.startswith(':'):
            potential_title = words_after_title[1:].strip()
            if '.' in potential_title:
                potential_title = potential_title.split('.')[0].strip()
            if potential_title:
                modified_config['style']['title'] = potential_title.capitalize()
    
    # Grid adjustments
    if 'grid' in prompt_lower:
        if 'add grid' in prompt_lower or 'show grid' in prompt_lower:
            for trace in modified_config.get('traces', []):
                trace['grid'] = True
        elif 'remove grid' in prompt_lower or 'hide grid' in prompt_lower:
            for trace in modified_config.get('traces', []):
                trace['grid'] = False
    
    # Legend position
    if 'legend' in prompt_lower:
        if 'right' in prompt_lower:
            modified_config['style']['legend_pos'] = 'right'
        elif 'bottom' in prompt_lower:
            modified_config['style']['legend_pos'] = 'bottom'
    
    return modified_config

def ai_assist_with_plot_config(prompt, config):
    """
    Use an AI service to modify the plot configuration based on the user's prompt.
    This function should be connected to a real AI service in production.
    """
    try:
        # For demo purposes, we'll use the simulation function
        # In production, replace this with actual API calls to your AI service
        modified_config = simulate_ai_response(prompt, config)
        
        # Validate the modified configuration
        # Make sure it has the required structure
        if 'style' not in modified_config or 'traces' not in modified_config:
            raise ValueError("AI response doesn't contain required style or traces keys")
        
        # Ensure all traces have the minimum required fields
        for trace in modified_config['traces']:
            if not isinstance(trace, dict):
                raise ValueError("Trace must be a dictionary")
            
            # Set default values for any missing required fields
            for key, default_value in DEFAULT_TRACE.items():
                if key not in trace:
                    trace[key] = default_value
        
        return modified_config
        
    except Exception as e:
        # Log the error and return the original config
        print(f"AI assistance error: {str(e)}")
        return config
