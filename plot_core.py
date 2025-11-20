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
    
    # Get valid columns and valid traces
    valid_cols = [col for col in used_cols if col in df.columns]
    valid_traces = [tr for tr in traces if tr.get('x') and tr.get('y') and 
                    tr.get('x') in df.columns and tr.get('y') in df.columns]
    
    if not valid_traces:
        # Create a simple empty figure if no valid traces
        fig, ax = plt.subplots(1, 1, figsize=(style['fig_width'], style['fig_height']))
        ax.text(0.5, 0.5, 'No valid data to plot. Please select X and Y columns.',
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=14)
        ax.set_axis_off()
        fig.suptitle(style['title'], fontsize=style['title_fontsize'])
        return fig, None
    
    # Create the subset dataframe with only the columns we need
    df_sub = df[valid_cols].copy()
    
    # Determine grid size
    max_row = max((tr.get('row', 1) for tr in valid_traces), default=1)
    max_col = max((tr.get('col', 1) for tr in valid_traces), default=1)

    # Adjust figure size for legend
    legend_pos = style.get('legend_pos', 'right')
    fig_w = style['fig_width'] * (1.15 if legend_pos == 'right' else 1)
    fig_h = style['fig_height'] * (1.15 if legend_pos == 'bottom' else 1)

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
            if not tr['x'] or not tr['y']:
                continue
                
            # Check for plot kind and x-column match (for secondary y-axis)
            plot_kind = tr.get('kind', None)
            
            # Determine which axis to use
            if tr_idx > 0 and tr['x'] == primary_x and not plot_kind:
                # Need secondary y-axis for non-specialized plots that share x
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
            
            # Check if we need to transform the data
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
                                tr['y'] = f'{col}_log'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_log'
                
                elif transform_type == 'sqrt':
                    # Square root transform
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_sqrt'] = np.sqrt(np.maximum(local_df[col], 0))
                            if tr.get('y') == col:
                                tr['y'] = f'{col}_sqrt'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_sqrt'
                
                elif transform_type == 'square':
                    # Square transform
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_squared'] = local_df[col] ** 2
                            if tr.get('y') == col:
                                tr['y'] = f'{col}_squared'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_squared'
                
                elif transform_type == 'inverse':
                    # Inverse transform (1/x)
                    for col in transform_cols:
                        if col in local_df.columns:
                            # Avoid division by zero
                            local_df[f'{col}_inverse'] = 1 / (local_df[col] + 1e-10)
                            if tr.get('y') == col:
                                tr['y'] = f'{col}_inverse'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_inverse'
                
                elif transform_type == 'zscore':
                    # Z-score standardization
                    for col in transform_cols:
                        if col in local_df.columns:
                            local_df[f'{col}_zscore'] = stats.zscore(local_df[col], nan_policy='omit')
                            if tr.get('y') == col:
                                tr['y'] = f'{col}_zscore'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_zscore'
                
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
                                tr['y'] = f'{col}_minmax'
                            if tr.get('x') == col:
                                tr['x'] = f'{col}_x'
            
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
            
            # Get x and y columns for plotting
            x_col = tr.get('x')
            y_col = tr.get('y')
            
            # Resolve colors according to the palette
            sc_color = resolve_color(tr.get('marker_color'), palette)
            ln_color = resolve_color(tr.get('line_color'), palette)
            
            # Use first available color if none specified
            if not sc_color and not ln_color:
                palette_colors = sns.color_palette(palette)
                default_color = palette_colors[tr_idx % len(palette_colors)]
                sc_color = default_color
                ln_color = default_color
            
            # Generate auto legend labels
            if not tr.get('label'):
                base_label = y_col  # Use Y column name as base label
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
            
            if plot_kind == 'scatter' or (not plot_kind and tr.get('mode', 'scatter') in ['scatter', 'scatter+line']):
                # Scatter plot
                if color_by and color_by in local_df.columns:
                    # For colored scatter, use matplotlib directly for per-point colors
                    sc = plot_ax.scatter(
                        local_df[x_col], local_df[y_col],
                        marker=tr.get('marker', 'o'), 
                        s=size_values,
                        c=colors, 
                        label=scatter_label
                    )
                else:
                    # Use seaborn for standard scatterplot
                    sc = sns.scatterplot(
                        x=local_df[x_col], y=local_df[y_col],
                        marker=tr.get('marker', 'o'), 
                        s=size_values,
                        color=sc_color, 
                        label=scatter_label,
                        ax=plot_ax, 
                        legend=False
                    )
            
            if plot_kind == 'line' or (not plot_kind and tr.get('mode', 'scatter') in ['line', 'scatter+line']):
                # Line plot
                ln = sns.lineplot(
                    x=local_df[x_col], y=local_df[y_col],
                    linestyle=tr.get('line_style', '-'), 
                    linewidth=tr.get('line_width', 2),
                    color=ln_color, 
                    label=line_label,
                    ax=plot_ax, 
                    legend=False
                )
            
            elif plot_kind == 'bar':
                # Bar plot
                bar_kws = {}
                if color_by and color_by in local_df.columns:
                    bar_kws['hue'] = color_by
                    bar_kws['palette'] = palette
                else:
                    bar_kws['color'] = sc_color
                
                # Create bar plot
                sns.barplot(
                    data=local_df, 
                    x=x_col, 
                    y=y_col,
                    **bar_kws, 
                    label=base_label,
                    ax=plot_ax
                )
            
            elif plot_kind == 'hist':
                # Histogram
                bins = tr.get('bins', 20)
                kde = tr.get('kde', False)
                hist_alpha = tr.get('hist_alpha', 0.7)
                kde_alpha = tr.get('kde_alpha', 1.0)
                
                # Create histogram
                sns.histplot(
                    data=local_df, 
                    x=y_col,  # Use y as the data column for histogram
                    bins=bins, 
                    kde=kde,
                    color=sc_color, 
                    label=base_label,
                    ax=plot_ax,
                    alpha=hist_alpha,
                    kde_kws={'alpha': kde_alpha, 'linewidth': 2}
                )
                
                # Set appropriate labels
                if tr.get('xlabel'):
                    plot_ax.set_xlabel(tr.get('xlabel'))
                else:
                    plot_ax.set_xlabel(y_col)
                
                if tr.get('ylabel'):
                    plot_ax.set_ylabel(tr.get('ylabel'))
                else:
                    plot_ax.set_ylabel('Frequency')
            
            elif plot_kind == 'kde' or plot_kind == 'density':
                # KDE plot
                sns.kdeplot(
                    data=local_df, 
                    x=y_col,
                    color=ln_color,
                    label=base_label,
                    ax=plot_ax,
                    fill=tr.get('fill', False),
                    alpha=tr.get('alpha', 0.7),
                    linewidth=tr.get('line_width', 2)
                )
                
                # Set appropriate labels
                if tr.get('xlabel'):
                    plot_ax.set_xlabel(tr.get('xlabel'))
                else:
                    plot_ax.set_xlabel(y_col)
                
                if tr.get('ylabel'):
                    plot_ax.set_ylabel(tr.get('ylabel'))
                else:
                    plot_ax.set_ylabel('Density')
            
            elif plot_kind == 'box':
                # Box plot
                box_kws = {}
                if color_by and color_by in local_df.columns:
                    box_kws['hue'] = color_by
                    box_kws['palette'] = palette
                else:
                    box_kws['color'] = sc_color
                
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
                    violin_kws['palette'] = palette
                else:
                    violin_kws['color'] = sc_color
                
                # Create violin plot
                sns.violinplot(
                    data=local_df, 
                    x=x_col, 
                    y=y_col,
                    **violin_kws, 
                    ax=plot_ax
                )
            
            elif plot_kind == 'heatmap':
                # Heatmap (requires x, y, and z)
                z_col = tr.get('z')
                if z_col and z_col in local_df.columns:
                    # Create pivot table
                    pivot_data = local_df.pivot(
                        index=y_col, 
                        columns=x_col, 
                        values=z_col
                    )
                    
                    # Create heatmap
                    sns.heatmap(
                        pivot_data,
                        cmap=tr.get('cmap', 'viridis'),
                        annot=tr.get('annot', False),
                        fmt=tr.get('fmt', '.2f'),
                        ax=plot_ax
                    )
            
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
            
            # Annotations/arrows
            if tr.get('arrow_x') is not None and tr.get('arrow_y') is not None and tr.get('arrow_text'):
                arrow_props = dict(arrowstyle=tr.get('arrow_style', '->'))
                if tr.get('arrow_color'):
                    arrow_props['color'] = resolve_color(tr.get('arrow_color'), palette)
                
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
                    fontsize=tr.get('arrow_fontsize', 10)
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
        fig.suptitle(style.get('title'), fontsize=style.get('title_fontsize', 16))

    # Adjust margins for legend and colorbars
    legend_margin = style.get('legend_margin', 0.15)
    legend_padding = style.get('legend_padding', 5)
    
    # Adjust based on whether we have colorbars
    if color_mappables:
        if style['legend_pos'] == 'right':
            # Make space for legend on right and colorbar at bottom
            fig.subplots_adjust(right=1-legend_margin, bottom=0.18, top=0.9)
            legend_kwargs = dict(
                loc='center left', 
                bbox_to_anchor=(1, 0.5), 
                borderaxespad=legend_padding
            )
        else:
            # Make space for legend at bottom and colorbar on right
            fig.subplots_adjust(bottom=legend_margin, right=0.85, top=0.9)
            legend_kwargs = dict(
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(5, len(set(all_labels))), 
                borderaxespad=legend_padding
            )
    else:
        # No colorbars, just regular legend placement
        if style['legend_pos'] == 'right':
            fig.subplots_adjust(right=1-legend_margin, top=0.9)
            legend_kwargs = dict(
                loc='center left', 
                bbox_to_anchor=(1, 0.5), 
                borderaxespad=legend_padding
            )
        else:
            fig.subplots_adjust(bottom=legend_margin, top=0.9)
            legend_kwargs = dict(
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(5, len(set(all_labels))), 
                borderaxespad=legend_padding
            )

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
                    formatter = PercentFormatter(xmax=100, decimals=0)
                    if orientation == 'vertical':
                        cbar.ax.yaxis.set_major_formatter(formatter)
                    else:
                        cbar.ax.xaxis.set_major_formatter(formatter)
            
            # Add label to colorbar
            cbar.set_label(label, size=style.get('ylabel_fontsize', 12))
            cbar.ax.tick_params(labelsize=style.get('ytick_fontsize', 10))

    # Final layout adjustments
    if style.get('tight_layout', True):
        # Apply tight layout with room for title and legend
        rect = [0, 0, 1, 0.95]  # Left, bottom, right, top
        
        if style['legend_pos'] == 'right':
            rect[2] = 1 - legend_margin  # Reduce width from right
        if style['legend_pos'] == 'bottom':
            rect[1] = legend_margin  # Reduce height from bottom
        if color_mappables and style['legend_pos'] == 'right':
            rect[1] = 0.2  # Additional space for colorbar at bottom
        if color_mappables and style['legend_pos'] == 'bottom':
            rect[2] = 0.85  # Additional space for colorbar at right
        
        fig.tight_layout(rect=rect)
    
    return fig, df_sub