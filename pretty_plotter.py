"""
Module: pretty_plotter
---------------------
Provides a function to convert existing Matplotlib plots into interactive Plotly subplots
with customizable styling, legends, annotations, and export options.
"""
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import plotly.tools as tls
import plotly.io as pio
from plotly.subplots import make_subplots


def pretty_plotter(
    plot_objs,
    layout=(1, 1),
    style_overrides=None,
    export_path=None,
    export_format='png',
    show=True,
    browser=True
):
    """
    Convert Matplotlib Figure or Axes objects into an interactive Plotly subplot.

    Parameters
    ----------
    plot_objs : list
        List of Matplotlib Figure or Axes objects containing completed plots.
    layout : tuple of int, default (1, 1)
        Number of rows and columns for the subplot grid.
    style_overrides : dict of int -> dict, optional
        Per-plot customization. Keys are zero-based plot indices; values are dicts
        supporting these keys:
          - 'marker': dict, marker styling for scatter traces.
          - 'colorbar': dict, styling for colorbars.
          - 'layout': dict, e.g. axis titles and fonts, like {'xaxis_title': 'X', 'font': {'family': 'Arial'}}.
          - 'legend': dict, controlling legend with keys 'show', 'x', 'y', 'fontsize'.
          - 'annotations': list of dict, each with annotation parameters for fig.add_annotation().
    export_path : str, optional
        File path to save figure. If provided, saves as `export_format`.
    export_format : str, default 'png'
        Format for export ('png', 'jpeg', 'svg', 'html'). Requires `kaleido` for static images.
    show : bool, default True
        Whether to display the figure after creation.
    browser : bool, default True
        If True and `show=True`, opens in external browser; otherwise uses the default renderer.

    Returns
    -------
    fig_plotly : plotly.graph_objs._figure.Figure
        The assembled interactive Plotly figure.

    Examples
    --------
    >>> from pretty_plotter import pretty_plotter
    >>> # Suppose funcs return Matplotlib Axes or Figures
    >>> fig1 = plt.figure(); ax1 = fig1.add_subplot(111); ax1.plot([1,2,3],[3,1,2])
    >>> fig2 = plt.figure(); ax2 = fig2.add_subplot(111); ax2.scatter([1,2,3],[2,3,1])
    >>> style = {
    ...     0: {'layout': {'xaxis_title':'Time', 'yaxis_title':'Value'},
    ...         'legend': {'show':True,'x':0.8,'y':0.9,'fontsize':12},
    ...         'annotations':[{'text':'Peak','x':2,'y':3,'arrowhead':2}]},
    ...     1: {'marker': {'size':12,'symbol':'circle'},
    ...         'layout': {'xaxis_title':'Feature','font':{'family':'Sans-Serif'}}}
    ... }
    >>> fig = pretty_plotter(
    ...     plot_objs=[ax1, ax2],
    ...     layout=(1, 2),
    ...     style_overrides=style,
    ...     export_path='output.html',
    ...     export_format='html'
    ... )
    """
    n_rows, n_cols = layout
    total_plots = len(plot_objs)
    fig = make_subplots(rows=n_rows, cols=n_cols)
    style_overrides = style_overrides or {}

    for idx, obj in enumerate(plot_objs):
        if idx >= total_plots:
            break
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        # Convert Matplotlib object to Plotly
        if isinstance(obj, Figure):
            sub_fig = tls.mpl_to_plotly(obj)
        else:
            sub_fig = tls.mpl_to_plotly(obj.figure)

        # Add each trace to the subplot grid
        for trace in sub_fig['data']:
            fig.add_trace(trace, row=row, col=col)

        overrides = style_overrides.get(idx, {})
        # Update marker styling
        if 'marker' in overrides:
            for trace in fig.select_traces(row=row, col=col):
                if hasattr(trace, 'marker'):
                    trace.marker.update(overrides['marker'])
        # Update colorbar styling
        if 'colorbar' in overrides:
            for trace in fig.select_traces(row=row, col=col):
                if hasattr(trace, 'colorbar'):
                    trace.colorbar.update(overrides['colorbar'])
        # Update layout (axis titles, fonts)
        if 'layout' in overrides:
            for k, v in overrides['layout'].items():
                axis_key = f"xaxis{(row-1)*n_cols+col}" if k.startswith('x') else f"yaxis{(row-1)*n_cols+col}"
                fig.layout[axis_key].update({k: v})
        # Update legend
        if 'legend' in overrides:
            fig.update_layout(
                showlegend=overrides['legend'].get('show', True),
                legend=dict(
                    x=overrides['legend'].get('x', 1.0),
                    y=overrides['legend'].get('y', 1.0),
                    font=dict(size=overrides['legend'].get('fontsize', 10))
                )
            )
        # Add annotations
        if 'annotations' in overrides:
            for ann in overrides['annotations']:
                fig.add_annotation(ann)

    fig.update_layout(height=400 * n_rows, width=400 * n_cols)

    # Export if requested
    if export_path:
        if export_format == 'html':
            pio.write_html(fig, export_path)
        else:
            pio.write_image(fig, export_path, format=export_format)

    # Show figure
    if show:
        if browser:
            pio.show(fig, renderer='browser')
        else:
            pio.show(fig)

    return fig
