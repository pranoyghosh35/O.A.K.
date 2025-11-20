"""
UI Components Module for Wora Seaborn
Contains functions for creating Dash UI components
"""

import dash
from dash import dcc, html
import dash_bootstrap_components as dbc
import json
from config_module import SUBPLOT_BG_COLORS, DEFAULT_TRACE, CSS_COLORS, MODES, LINESTYLES, LEG_POS, PALETTES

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
            
            # Column 2, Row 2
            html.Div([
                html.Label('Mode', className='field-label'),
                dcc.Dropdown(id={'type':'mode','idx':i}, options=[{'label':m,'value':m} for m in MODES], value=tr['mode']),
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
                    options=opts,
                    value=tr.get('color_by'),  # This will be None by default
                    placeholder='None (select to color by column)',
                    clearable=True  # Allow user to clear selection
                ),
            ], className='field-container'),
            # Column 2 - Diverging Scale Checkbox (only enabled when color_by is selected)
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
                        dcc.Input(id={'type':'xt','idx':i}, value=','.join(map(str,tr['xticks']))),
                    ], className='field-container'),
                    
                    # Column 2, Row 1
                    html.Div([
                        html.Label('Y Ticks', className='field-label'),
                        dcc.Input(id={'type':'yt','idx':i}, value=','.join(map(str,tr['yticks']))),
                    ], className='field-container'),
                ], className='grid-2col'),
                
                html.Div([
                    # Column 1, Row 2
                    html.Div([
                        html.Label('X Lim', className='field-label'),
                        dcc.Input(id={'type':'xlim','idx':i}, value=','.join(map(str,tr['xlim']))),
                    ], className='field-container'),
                    
                    # Column 2, Row 2
                    html.Div([
                        html.Label('Y Lim', className='field-label'),
                        dcc.Input(id={'type':'ylim','idx':i}, value=','.join(map(str,tr['ylim']))),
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
                
                # Arrow (special case with 3 inputs)
                html.Div([
                    html.Label('Arrow x,y,text', className='field-label'),
                    html.Div([
                        dcc.Input(id={'type':'ax','idx':i}, placeholder='x', value=tr['arrow_x'], style={'flex': 1}),
                        dcc.Input(id={'type':'ay','idx':i}, placeholder='y', value=tr['arrow_y'], style={'flex': 1}),
                        dcc.Input(id={'type':'at','idx':i}, placeholder='text', value=tr['arrow_text'], style={'flex': 2}),
                    ], style={'display': 'flex', 'gap': '0.5rem'}),
                ], className='field-container'),
            ], className='collapsible-content', id={'type': 'content', 'section': 'elements', 'idx': i}, 
            style={'display': 'none'}),
        ]),
    ], className='subplot-panel', style={'backgroundColor': bg_color})

def create_app_layout(config, df_columns):
    """Create the main app layout"""
    # Create a color datalist
    color_datalist = html.Datalist(
        id='color-options',
        children=[html.Option(value=c) for c in CSS_COLORS]
    )
    
    # Create the first trace panel
    panel = create_trace_panel(0, config['traces'][0] if config['traces'] else DEFAULT_TRACE, df_columns)

    return html.Div(style={'display':'flex'}, children=[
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
            
            # New toggle switch for UI/JSON mode
            html.Div(className='switch-container', children=[
                html.Label(className='switch', children=[
                    dcc.RadioItems(
                        id='ui-json-toggle',
                        options=[
                            {'label': 'GUI', 'value': 'gui'},
                            {'label': 'JSON', 'value': 'json'}
                        ],
                        value='gui',
                        className='toggle-radio',
                        style={'display': 'none'}  # Hide the actual radio buttons
                    ),
                    html.Span(className='slider')
                ]),
                html.Span("GUI Mode", id='toggle-label'),
                html.Span(" ↔ JSON Mode")
            ]),
            
            # AI Assistant button - only visible in JSON mode
            html.Button('🤖 AI Assist', id='ai-assist', className='ai-button', 
                    style={'display': 'none'}),
            
            # Modal for AI request input
            dbc.Modal(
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
            ),
            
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
                
                # ... rest of global settings, font settings, legend settings
                # (abbreviated for brevity)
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
            
            # JSON Editor (initially hidden)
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

def create_custom_css():
    """Return the custom CSS for the app"""
    return '''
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
    
    /* Toggle switch styling */
    .switch-container {
        display: flex;
        align-items: center;
        margin-bottom: 15px;
    }
    
    .switch {
        position: relative;
        display: inline-block;
        width: 60px;
        height: 34px;
        margin-right: 10px;
    }
    
    .switch input { 
        opacity: 0;
        width: 0;
        height: 0;
    }
    
    .slider {
        position: absolute;
        cursor: pointer;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background-color: #ccc;
        transition: .4s;
        border-radius: 34px;
    }
    
    .slider:before {
        position: absolute;
        content: "";
        height: 26px;
        width: 26px;
        left: 4px;
        bottom: 4px;
        background-color: white;
        transition: .4s;
        border-radius: 50%;
    }
    
    input:checked + .slider {
        background-color: #2196F3;
    }
    
    input:checked + .slider:before {
        transform: translateX(26px);
    }
    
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
    '''
