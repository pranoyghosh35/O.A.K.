"""
Core Plotting Module for Wora Seaborn
Handles the actual creation of plots using Seaborn/Matplotlib
"""

import os
import json
import zipfile
import base64
from datetime import datetime
from collections import defaultdict
import io

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap

from config_module import resolve_color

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
    """Create a plot based on the configuration but don't save it."""
    style = config['style']
    traces = config['traces']
    palette = style.get('palette', 'deep')

    # Check if traces list is empty or all traces have invalid x/y
    valid_traces = [tr for tr in traces if tr.get('x') and tr.get('y')]
    if not valid_traces:
        # Create a simple empty figure if no valid traces
        fig, ax = plt.subplots(1, 1, figsize=(style['fig_width'], style['fig_height']))
        ax.text(0.5, 0.5, 'No valid data to plot. Please select X and Y columns.',
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=14)
        ax.set_axis_off()
        fig.suptitle(style['title'], fontsize=style['title_fontsize'])
        return fig, None

    # subset
    cols = []
    for tr in valid_traces:
        if tr['x']: cols.append(tr['x'])
        if tr['y']: cols.append(tr['y'])
        if tr.get('color_by'): cols.append(tr['color_by'])
    df_sub = df[list(dict.fromkeys(cols))]

    # grid size
    max_row = max(tr['row'] for tr in valid_traces)
    max_col = max(tr['col'] for tr in valid_traces)

    # enlarge if legend outside
    fig_w = style['fig_width'] * (1.15 if style['legend_pos']=='right' else 1)
    fig_h = style['fig_height'] * (1.15 if style['legend_pos']=='bottom' else 1)

    sns.set_theme(style='ticks', palette=palette)
    fig, axes = plt.subplots(max_row, max_col, figsize=(fig_w, fig_h), squeeze=False)

    # Set global legend font size
    plt.rc('legend', fontsize=style['legend_fontsize'])  

    # group traces by cell
    from collections import defaultdict
    cell_traces = defaultdict(list)
    for tr in valid_traces:
        cell_traces[(tr['row'], tr['col'])].append(tr)

    all_handles, all_labels = [], []
    color_mappables = []  # To store colorbar information

    for (r, c), trs in cell_traces.items():
        ax = axes[r-1][c-1]
        primary_x = trs[0]['x']
        ax2 = None  # Initialize ax2 for each subplot
        
        # Apply font sizes to this specific axes
        ax.tick_params(axis='x', labelsize=style['xtick_fontsize'])
        ax.tick_params(axis='y', labelsize=style['ytick_fontsize'])
        ax.xaxis.label.set_fontsize(style['xlabel_fontsize'])
        ax.yaxis.label.set_fontsize(style['ylabel_fontsize'])

        for idx, tr in enumerate(trs):
            if not tr['x'] or not tr['y']:
                continue
            # choose axis
            if idx > 0 and tr['x'] == primary_x:
                if ax2 is None:
                    ax2 = ax.twinx()
                    # Apply font sizes to secondary y-axis when created
                    ax2.tick_params(axis='y', labelsize=style['ytick_fontsize'])
                    ax2.yaxis.label.set_fontsize(style['ylabel_fontsize'])
                plot_ax = ax2
            else:
                plot_ax = ax

            # Resolve colors according to the palette
            sc_color = resolve_color(tr['marker_color'], palette)
            ln_color = resolve_color(tr['line_color'], palette)

            # Generate auto legend labels when not provided
            if not tr['label']:
                base_label = tr['y']  # Use Y column name as base label
            else:
                base_label = tr['label']
            
            # Check if we're coloring by a column
            color_by = tr.get('color_by')
            use_diverging = tr.get('use_diverging', False)  # Check for diverging scale option
            
            if color_by and color_by in df_sub.columns:
                # Get the data for coloring
                color_data = df_sub[color_by]
                
                # Skip if all values are NaN
                if color_data.isna().all():
                    colors = sc_color
                else:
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
                        if len(color_data_clean.unique()) <= 1:
                            colors = sc_color
                        else:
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
                            
                            # Check if we should use diverging scale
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
                                    # For each value, calculate its percent change and map to a color
                                    colors = []
                                    for val in color_data:
                                        if pd.notna(val):
                                            pct = ((val - median_val) / abs(median_val)) * 100
                                            colors.append(cmap(norm(pct)))
                                        else:
                                            # NaN values are gray
                                            colors.append((0.7, 0.7, 0.7, 1.0))
                                else:
                                    # If median is zero, can't calculate percent change
                                    # Fall back to regular coloring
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
            else:
                # Use regular colors as before
                colors = sc_color
                
            # draw without per-axis legend
            if tr['mode'] in ('scatter','scatter+line'):
                scatter_label = f"{base_label} data" if tr['mode'] == 'scatter+line' else base_label
                
                if color_by and color_by in df_sub.columns:
                    # For colored scatter, we can't use seaborn directly
                    sc = plot_ax.scatter(
                        df_sub[tr['x']], df_sub[tr['y']],
                        marker=tr['marker'], s=tr['marker_size'],
                        c=colors, label=scatter_label
                    )
                else:
                    sc = sns.scatterplot(
                        x=df_sub[tr['x']], y=df_sub[tr['y']],
                        marker=tr['marker'], s=tr['marker_size'],
                        color=colors, label=scatter_label,
                        ax=plot_ax, legend=False
                    )
                
            if tr['mode'] in ('line','scatter+line'):
                line_label = f"{base_label} line" if tr['mode'] == 'scatter+line' else base_label
                
                ln = sns.lineplot(
                    x=df_sub[tr['x']], y=df_sub[tr['y']],
                    linestyle=tr['line_style'], linewidth=tr['line_width'],
                    color=ln_color, label=line_label,
                    ax=plot_ax, legend=False
                )

            # ticks/limits
            if tr['xticks']:
                plot_ax.set_xticks(tr['xticks'])
            if tr['yticks']:
                plot_ax.set_yticks(tr['yticks'])
            plot_ax.tick_params(axis='x', rotation=tr['tick_rotation'])
            if tr['xlim']:
                plot_ax.set_xlim(tr['xlim'])
            if tr['ylim']:
                plot_ax.set_ylim(tr['ylim'])

            # grid only if requested
            if tr['grid']:
                plot_ax.grid(True,
                             linestyle=tr['grid_style'],
                             color=resolve_color(tr['grid_color'], palette),
                             linewidth=tr['grid_width'])
            # v/h lines
            if tr['vline'] is not None:
                plot_ax.axvline(tr['vline'], color='black')
            if tr['hline'] is not None:
                plot_ax.axhline(tr['hline'], color='black')
            # arrows
            if tr['arrow_x'] is not None and tr['arrow_y'] is not None and tr['arrow_text']:
                plot_ax.annotate(
                    tr['arrow_text'],
                    xy=(tr['arrow_x'], tr['arrow_y']),
                    arrowprops=dict(arrowstyle='->')
                )

            # labels
            if tr['xlabel']:
                ax.set_xlabel(tr['xlabel'])
            elif tr['x']:
                ax.set_xlabel(tr['x'])

            if tr['ylabel']:
                plot_ax.set_ylabel(tr['ylabel'])
            elif tr['y']:
                plot_ax.set_ylabel(tr['y'])

            # collect legend entries
            h, l = plot_ax.get_legend_handles_labels()
            all_handles += h
            all_labels += l

    # remove empty axes
    occupied = set(cell_traces.keys())
    for i in range(max_row):
        for j in range(max_col):
            if (i+1, j+1) not in occupied:
                fig.delaxes(axes[i][j])

    # title
    fig.suptitle(style['title'], fontsize=style['title_fontsize'])

    # adjust margins for legend and colorbars
    legend_margin = style.get('legend_margin', 0.15)
    
    # Adjust based on whether we have colorbars
    if color_mappables:
        if style['legend_pos'] == 'right':
            # Make space for legend on right and colorbar at bottom
            fig.subplots_adjust(right=1-legend_margin, bottom=0.18, top=0.9)
            legend_kwargs = dict(loc='center left', bbox_to_anchor=(1, 0.5), 
                                borderaxespad=style.get('legend_padding', 5))
        else:
            # Make space for legend at bottom and colorbar on right
            fig.subplots_adjust(bottom=legend_margin, right=0.85, top=0.9)
            legend_kwargs = dict(loc='upper center', bbox_to_anchor=(0.5, -0.05),
                                ncol=min(5, len(set(all_labels))), 
                                borderaxespad=style.get('legend_padding', 5))
    else:
        # No colorbars, just regular legend placement
        if style['legend_pos'] == 'right':
            fig.subplots_adjust(right=1-legend_margin, top=0.9)
            legend_kwargs = dict(loc='center left', bbox_to_anchor=(1, 0.5), 
                                borderaxespad=style.get('legend_padding', 5))
        else:
            fig.subplots_adjust(bottom=legend_margin, top=0.9)
            legend_kwargs = dict(loc='upper center', bbox_to_anchor=(0.5, -0.05),
                                ncol=min(5, len(set(all_labels))), 
                                borderaxespad=style.get('legend_padding', 5))

    # draw combined legend without duplicates
    unique = dict(zip(all_labels, all_handles))
    if unique:
        # Make sure legend is shown even if there's only one entry
        fig.legend(list(unique.values()), list(unique.keys()), **legend_kwargs)

    # Add colorbars
    if color_mappables:
        for i, cbar_info in enumerate(color_mappables):
            mappable = cbar_info['mappable']
            label = cbar_info['label']
            
            # Set colorbar position based on legend position (opposite to legend)
            if style['legend_pos'] == 'right':
                # Horizontal colorbar at the bottom, more centered and stretched
                cax = fig.add_axes([0.25, 0.05, 0.5, 0.02])  # [left, bottom, width, height]
                orientation = 'horizontal'
                fig.subplots_adjust(bottom=0.2)
            else:
                # Vertical colorbar on the right, more centered and stretched
                cax = fig.add_axes([0.88, 0.25, 0.02, 0.5])  # [left, bottom, width, height]
                orientation = 'vertical'
            
            # For categorical data, set discrete ticks
            if cbar_info.get('categorical', False):
                categories = cbar_info['categories']
                num_categories = len(categories)
                
                # For discrete colorbars, we need to set boundaries correctly
                boundaries = np.arange(num_categories + 1) - 0.5
                
                # Create a new norm with explicit boundaries
                norm = mcolors.BoundaryNorm(boundaries, num_categories)
                
                # Create the colorbar with discrete segments
                cbar = fig.colorbar(
                    mappable, 
                    cax=cax,
                    orientation=orientation,
                    spacing='proportional',
                    ticks=np.arange(num_categories),  # Center ticks on categories
                    boundaries=boundaries
                )
                
                # Set tick labels to category names
                cbar.set_ticklabels(categories)
                
            else:
                # Create normal colorbar for continuous data
                cbar = fig.colorbar(mappable, cax=cax, orientation=orientation)

                if "% change from median" in label:
                    formatter = plt.matplotlib.ticker.PercentFormatter(xmax=100, decimals=0)
                    cbar.ax.yaxis.set_major_formatter(formatter) if orientation == 'vertical' else cbar.ax.xaxis.set_major_formatter(formatter)
            
            # Add label to colorbar
            cbar.set_label(label, size=style['ylabel_fontsize'])
            cbar.ax.tick_params(labelsize=style['ytick_fontsize'])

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
