"""
Controller Module for Wora Seaborn
Handles the callbacks and app logic
"""

import json
import traceback
import copy
import dash
from dash import Input, Output, State, ALL, MATCH, ctx
from dash.exceptions import PreventUpdate

from config_module import DEFAULT_TRACE, parse_input_list
from plot_core import create_plot, get_figure_as_base64, save_oakfig
from ai_module import ai_assist_with_plot_config

def register_callbacks(app, df, output_dir):
    """Register all callbacks for the app"""
    
    # Toggle between GUI and JSON mode
    @app.callback(
        [Output('gui-container', 'style'),
         Output('json-editor', 'style'),
         Output('toggle-label', 'children'),
         Output('ai-assist', 'style'),
         Output('json-editor', 'value')],
        [Input('ui-json-toggle', 'value'),
         Input('current_config', 'data')]
    )
    def toggle_ui_mode(toggle_value, current_config):
        # Check if the toggle is set to JSON mode
        is_json_mode = (toggle_value == 'json')
        
        if is_json_mode:
            # Update JSON editor with current config when switching to JSON mode
            json_str = json.dumps(current_config if current_config else {}, indent=2)
            return {'display': 'none'}, {'display': 'block'}, "GUI Mode", {'display': 'block'}, json_str
        else:
            return {'display': 'block'}, {'display': 'none'}, "GUI Mode", {'display': 'none'}, dash.no_update

    # Handle AI assist button click - open modal
    @app.callback(
        Output('ai-modal', 'is_open'),
        [Input('ai-assist', 'n_clicks'),
         Input('ai-submit', 'n_clicks'),
         Input('ai-cancel', 'n_clicks')],
        [State('ai-modal', 'is_open')]
    )
    def toggle_ai_modal(assist_clicks, submit_clicks, cancel_clicks, is_open):
        ctx_msg = dash.callback_context.triggered[0]['prop_id'].split('.')[0]
        if ctx_msg == 'ai-assist':
            return True
        elif ctx_msg in ['ai-submit', 'ai-cancel']:
            return False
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
            raise PreventUpdate
        
        try:
            # Parse current JSON
            current_config = json.loads(current_json)
            
            # Get AI assistance
            modified_config = ai_assist_with_plot_config(prompt, current_config)
            
            # Return the modified JSON
            return json.dumps(modified_config, indent=2), f"AI assistance applied: {prompt}"
                
        except Exception as e:
            return current_json, f"Error processing AI request: {str(e)}"
     
    @app.callback(
        [Output('plot', 'src'), 
         Output('current_config', 'data'),
         Output('err', 'children')],
        [Input('replot', 'n_clicks'),
         Input('ui-json-toggle', 'value')],
        [State('json-editor', 'value'),
         # ... all GUI States here ...
         State('title', 'value'), 
         State('palette', 'value'), 
         State('legend_pos', 'value'),
         State('fw', 'value'), 
         State('fh', 'value'),
         State('title_fontsize', 'value'), 
         State('xlabel_fontsize', 'value'), 
         State('ylabel_fontsize', 'value'),
         State('xtick_fontsize', 'value'), 
         State('ytick_fontsize', 'value'),
         State('legend_fontsize', 'value'), 
         State('legend_padding', 'value'), 
         State('legend_margin', 'value'),
         State({'type': 'x', 'idx': ALL}, 'value'), 
         State({'type': 'y', 'idx': ALL}, 'value'),
         State({'type': 'color_by', 'idx': ALL}, 'value'),
         State({'type': 'use_diverging', 'idx': ALL}, 'value'),  
         State({'type': 'label', 'idx': ALL}, 'value'), 
         State({'type': 'xlabel', 'idx': ALL}, 'value'),
         State({'type': 'ylabel', 'idx': ALL}, 'value'), 
         State({'type': 'mode', 'idx': ALL}, 'value'),
         State({'type': 'marker', 'idx': ALL}, 'value'), 
         State({'type': 'mcol', 'idx': ALL}, 'value'),
         State({'type': 'msize', 'idx': ALL}, 'value'), 
         State({'type': 'lstyle', 'idx': ALL}, 'value'),
         State({'type': 'lcol', 'idx': ALL}, 'value'), 
         State({'type': 'lwidth', 'idx': ALL}, 'value'),
         State({'type': 'xt', 'idx': ALL}, 'value'), 
         State({'type': 'yt', 'idx': ALL}, 'value'),
         State({'type': 'trot', 'idx': ALL}, 'value'), 
         State({'type': 'xlim', 'idx': ALL}, 'value'),
         State({'type': 'ylim', 'idx': ALL}, 'value'), 
         State({'type': 'grid', 'idx': ALL}, 'value'),
         State({'type': 'gs', 'idx': ALL}, 'value'), 
         State({'type': 'gcol', 'idx': ALL}, 'value'),
         State({'type': 'gw', 'idx': ALL}, 'value'), 
         State({'type': 'vl', 'idx': ALL}, 'value'),
         State({'type': 'hl', 'idx': ALL}, 'value'), 
         State({'type': 'ax', 'idx': ALL}, 'value'),
         State({'type': 'ay', 'idx': ALL}, 'value'), 
         State({'type': 'at', 'idx': ALL}, 'value'),
         State({'type': 'rw', 'idx': ALL}, 'value'), 
         State({'type': 'cl', 'idx': ALL}, 'value')]
    )
    def update_plot(n_clicks, toggle_value, json_editor_value, title, palette, legend_pos, fw, fh,
                    title_fs, xlabel_fs, ylabel_fs, xtick_fs, ytick_fs,
                    legend_fs, legend_pad, legend_margin,
                    xs, ys, color_bys, use_divergings, labels, xlabels, ylabels, modes, markers, mcols, msizes,
                    lstyles, lcols, lwidths, xts, yts, trots, xlims, ylims,
                    grids, gss, gcols, gws, vls, hls, axs, ays, ats, rws, cls):
        if not ctx.triggered:
            raise PreventUpdate
        
        try:
            # Convert toggle_value to boolean for easier logic
            is_json_mode = (toggle_value == 'json')
            
            if is_json_mode:
                # Parse the JSON from the editor
                try:
                    new_config = json.loads(json_editor_value)
                except json.JSONDecodeError as e:
                    return dash.no_update, dash.no_update, f"JSON Error: {str(e)}"
            else:
                # Build config from GUI elements
                style = {
                    'title': title, 'palette': palette, 'legend_pos': legend_pos,
                    'fig_width': float(fw) if fw else 12, 
                    'fig_height': float(fh) if fh else 6,
                    'title_fontsize': int(title_fs) if title_fs else 16, 
                    'xlabel_fontsize': int(xlabel_fs) if xlabel_fs else 12,
                    'ylabel_fontsize': int(ylabel_fs) if ylabel_fs else 12, 
                    'xtick_fontsize': int(xtick_fs) if xtick_fs else 10,
                    'ytick_fontsize': int(ytick_fs) if ytick_fs else 10,
                    'legend_fontsize': int(legend_fs) if legend_fs else 10, 
                    'legend_padding': int(legend_pad) if legend_pad else 5,
                    'legend_margin': float(legend_margin) if legend_margin else 0.15
                }
                traces = []
                for i in range(len(xs)):
                    tr = copy.deepcopy(DEFAULT_TRACE)
                    tr.update(
                        x=xs[i], y=ys[i], label=labels[i],
                        color_by=color_bys[i] if color_bys[i] else None, 
                        use_diverging=bool(use_divergings[i]),
                        xlabel=xlabels[i], ylabel=ylabels[i],
                        mode=modes[i], marker=markers[i],
                        marker_color=mcols[i], marker_size=int(msizes[i]) if msizes[i] else 50,
                        line_style=lstyles[i], line_color=lcols[i],
                        line_width=int(lwidths[i]) if lwidths[i] else 2,
                        xticks=parse_input_list(xts[i]),
                        yticks=parse_input_list(yts[i]),
                        tick_rotation=int(trots[i]) if trots[i] else 45,
                        xlim=parse_input_list(xlims[i]),
                        ylim=parse_input_list(ylims[i]),
                        grid=bool(grids[i]),
                        grid_style=gss[i],
                        grid_color=gcols[i],
                        grid_width=int(gws[i]) if gws[i] else 1,
                        vline=float(vls[i]) if vls[i] else None,
                        hline=float(hls[i]) if hls[i] else None,
                        arrow_x=float(axs[i]) if axs[i] else None,
                        arrow_y=float(ays[i]) if ays[i] else None,
                        arrow_text=ats[i],
                        row=int(rws[i]) if rws[i] else 1, 
                        col=int(cls[i]) if cls[i] else 1
                    )
                    traces.append(tr)
                
                new_config = {'style': style, 'traces': traces}
            
            # Create the plot with the config
            fig, _ = create_plot(df, new_config)
            
            # Convert figure to base64 for display
            img_src = get_figure_as_base64(fig)
            
            return img_src, new_config, ''
        except Exception as e:
            return dash.no_update, dash.no_update, traceback.format_exc()

    @app.callback(
        [Output('status_msg', 'children', allow_duplicate=True)],
        Input('save_oakfig', 'n_clicks'),
        [State('ui-json-toggle', 'value'),
         State('json-editor', 'value'),
         State('current_config', 'data')],
        prevent_initial_call=True
    )
    def save_oakfig_file(n_clicks, toggle_value, json_value, current_config):
        if not n_clicks:
            raise PreventUpdate
        
        try:
            # Convert toggle_value to boolean for easier logic
            is_json_mode = (toggle_value == 'json')
            
            if is_json_mode:
                # Parse the JSON from the editor for saving
                try:
                    config_to_save = json.loads(json_value)
                except json.JSONDecodeError as e:
                    return [f"JSON Error: {str(e)}"]
            else:
                # Use the current config from the GUI
                config_to_save = current_config
            
            # Save the .oakfig file
            oak_path = save_oakfig(df, config_to_save, output_dir)
            return [f"Saved to {oak_path}"]
        except Exception as e:
            return [f"Error saving: {str(e)}"]

    # Add Subplot callback
    @app.callback(
        Output('panels', 'children'),
        Input('add_subplot', 'n_clicks'),
        [State('panels', 'children')]
    )
    def add_subplot(n_clicks, current_panels):
        if not n_clicks:
            raise PreventUpdate
        
        # Create a new panel with default trace settings
        from ui_components import create_trace_panel
        
        new_trace = copy.deepcopy(DEFAULT_TRACE)
        new_trace['row'] = 1  # Default to row 1
        new_trace['col'] = len(current_panels) + 1  # Place in next column
        
        new_panel = create_trace_panel(len(current_panels), new_trace, df.columns)
        return current_panels + [new_panel]

    # Toggle section visibility callbacks
    @app.callback(
        [Output({'type': 'content', 'section': MATCH, 'idx': MATCH}, 'style'),
         Output({'type': 'toggle', 'section': MATCH, 'idx': MATCH}, 'children')],
        Input({'type': 'toggle', 'section': MATCH, 'idx': MATCH}, 'n_clicks'),
        State({'type': 'content', 'section': MATCH, 'idx': MATCH}, 'style')
    )
    def toggle_section(n_clicks, current_style):
        if not n_clicks:
            raise PreventUpdate
        
        if current_style.get('display') == 'none':
            return {'display': 'block'}, '▼'
        else:
            return {'display': 'none'}, '▶'

    # Dropdown-to-input sync callbacks for color selections
    @app.callback(
        Output({'type': 'mcol', 'idx': MATCH}, 'value'),
        Input({'type': 'mcol_select', 'idx': MATCH}, 'value'),
        State({'type': 'mcol', 'idx': MATCH}, 'value')
    )
    def sync_marker_color(dropdown_val, input_val):
        if dropdown_val:
            return dropdown_val
        return input_val

    @app.callback(
        Output({'type': 'lcol', 'idx': MATCH}, 'value'),
        Input({'type': 'lcol_select', 'idx': MATCH}, 'value'),
        State({'type': 'lcol', 'idx': MATCH}, 'value')
    )
    def sync_line_color(dropdown_val, input_val):
        if dropdown_val:
            return dropdown_val
        return input_val

    @app.callback(
        Output({'type': 'gcol', 'idx': MATCH}, 'value'),
        Input({'type': 'gcol_select', 'idx': MATCH}, 'value'),
        State({'type': 'gcol', 'idx': MATCH}, 'value')
    )
    def sync_grid_color(dropdown_val, input_val):
        if dropdown_val:
            return dropdown_val
        return input_val
