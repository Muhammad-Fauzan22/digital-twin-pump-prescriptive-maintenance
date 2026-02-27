"""
web_dashboard.py
================
Web-based dashboard menggunakan Dash untuk real-time monitoring.
Menampilkan status pompa, prediksi, dan rekomendasi secara interaktif.
"""

import os
import sys
import json
import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class PumpDashboard:
    """
    Dashboard class untuk monitoring pompa sentrifugal.
    """
    
    def __init__(self,
                 title: str = "Digital Twin - Pump CP02-241-P9011B",
                 debug: bool = False):
        """
        Inisialisasi dashboard.
        
        Parameters:
        -----------
        title : str
            Judul dashboard
        debug : bool
            Debug mode
        """
        self.title = title
        self.debug = debug
        
        # Initialize Dash app
        self.app = dash.Dash(
            __name__,
            title=title,
            update_title=None
        )
        
        # Data storage
        self.historical_data = pd.DataFrame()
        self.current_state = {
            'condition': 'normal',
            'probability': {'normal': 0.95, 'pre_bearing': 0.02, 'pre_seal': 0.02, 'pre_hydraulic': 0.01},
            'rul': 120,
            'rpn': 45,
            'vibration': 2.3,
            'temperature': 42,
            'efficiency': 82,
            'npsh_margin': 5.2,
            'recommendation': 'Normal operation. Continue routine monitoring.'
        }
        
        # Layout
        self._setup_layout()
        
        # Callbacks
        self._setup_callbacks()
        
        logger.info(f"[Dashboard] Initialized: {title}")
    
    def _setup_layout(self):
        """Setup dashboard layout."""
        
        # Color scheme
        colors = {
            'background': '#1a1a2e',
            'card': '#16213e',
            'text': '#eaeaea',
            'primary': '#0f3460',
            'accent': '#e94560',
            'success': '#00d9a5',
            'warning': '#ffc107',
            'danger': '#dc3545'
        }
        
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🔧 Digital Twin - Centrifugal Pump Monitor", 
                       style={'color': colors['text'], 'margin': '0'}),
                html.P(id='last-update', children=f"Last Update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                      style={'color': colors['text'], 'margin': '0', 'fontSize': '14px'})
            ], style={
                'backgroundColor': colors['primary'],
                'padding': '20px',
                'display': 'flex',
                'justifyContent': 'space-between',
                'alignItems': 'center'
            }),
            
            # Main content
            html.Div([
                # Row 1: KPI Cards
                html.Div([
                    # Condition Card
                    html.Div([
                        html.H3("Condition", style={'color': colors['text'], 'marginTop': '0'}),
                        html.H1(id='condition-display', children="NORMAL",
                               style={'color': colors['success'], 'fontSize': '48px'}),
                        html.P(id='probability-display', children="95% confidence",
                              style={'color': colors['text']})
                    ], className='card', style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'margin': '10px'
                    }),
                    
                    # RUL Card
                    html.Div([
                        html.H3("Remaining Life", style={'color': colors['text'], 'marginTop': '0'}),
                        html.H1(id='rul-display', children="120 days",
                               style={'color': colors['accent'], 'fontSize': '48px'}),
                        html.P("Estimated remaining useful life",
                              style={'color': colors['text']})
                    ], className='card', style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'margin': '10px'
                    }),
                    
                    # RPN Card
                    html.Div([
                        html.H3("Risk Priority", style={'color': colors['text'], 'marginTop': '0'}),
                        html.H1(id='rpn-display', children="45",
                               style={'color': colors['success'], 'fontSize': '48px'}),
                        html.P("Dynamic RPN score",
                              style={'color': colors['text']})
                    ], className='card', style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'margin': '10px'
                    }),
                    
                    # Status Card
                    html.Div([
                        html.H3("System Status", style={'color': colors['text'], 'marginTop': '0'}),
                        html.H1(id='status-display', children="🟢",
                               style={'fontSize': '48px'}),
                        html.P("All systems operational",
                              style={'color': colors['text']})
                    ], className='card', style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'margin': '10px'
                    }),
                ], style={'display': 'flex', 'flexWrap': 'wrap'}),
                
                # Row 2: Charts
                html.Div([
                    # Vibration Trend
                    html.Div([
                        html.H3("Vibration Trend", style={'color': colors['text']}),
                        dcc.Graph(id='vibration-chart')
                    ], style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'minWidth': '400px',
                        'margin': '10px'
                    }),
                    
                    # Probability Distribution
                    html.Div([
                        html.H3("Condition Probability", style={'color': colors['text']}),
                        dcc.Graph(id='probability-chart')
                    ], style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'minWidth': '400px',
                        'margin': '10px'
                    }),
                ], style={'display': 'flex', 'flexWrap': 'wrap'}),
                
                # Row 3: Additional Charts
                html.Div([
                    # Temperature Chart
                    html.Div([
                        html.H3("Temperature & Efficiency", style={'color': colors['text']}),
                        dcc.Graph(id='temp-efficiency-chart')
                    ], style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'minWidth': '400px',
                        'margin': '10px'
                    }),
                    
                    # NPSH Chart
                    html.Div([
                        html.H3("NPSH Margin", style={'color': colors['text']}),
                        dcc.Graph(id='npsh-chart')
                    ], style={
                        'backgroundColor': colors['card'],
                        'padding': '20px',
                        'borderRadius': '10px',
                        'flex': '1',
                        'minWidth': '400px',
                        'margin': '10px'
                    }),
                ], style={'display': 'flex', 'flexWrap': 'wrap'}),
                
                # Row 4: Recommendation
                html.Div([
                    html.H3("📋 Maintenance Recommendation", style={'color': colors['text']}),
                    html.Div(id='recommendation-display', 
                            children="Normal operation. Continue routine monitoring.",
                            style={
                                'backgroundColor': colors['primary'],
                                'padding': '20px',
                                'borderRadius': '10px',
                                'color': colors['text'],
                                'fontSize': '18px'
                            })
                ], style={
                    'backgroundColor': colors['card'],
                    'padding': '20px',
                    'borderRadius': '10px',
                    'margin': '10px'
                }),
                
                # Row 5: Controls
                html.Div([
                    html.Button('Simulate Normal', id='btn-normal', n_clicks=0,
                               style={'margin': '5px', 'padding': '10px 20px', 
                                     'backgroundColor': colors['success'], 'color': 'white',
                                     'border': 'none', 'borderRadius': '5px'}),
                    html.Button('Simulate Pre-Bearing', id='btn-bearing', n_clicks=0,
                               style={'margin': '5px', 'padding': '10px 20px', 
                                     'backgroundColor': colors['warning'], 'color': 'black',
                                     'border': 'none', 'borderRadius': '5px'}),
                    html.Button('Simulate Pre-Seal', id='btn-seal', n_clicks=0,
                               style={'margin': '5px', 'padding': '10px 20px', 
                                     'backgroundColor': colors['warning'], 'color': 'black',
                                     'border': 'none', 'borderRadius': '5px'}),
                    html.Button('Simulate Pre-Hydraulic', id='btn-hydraulic', n_clicks=0,
                               style={'margin': '5px', 'padding': '10px 20px', 
                                     'backgroundColor': colors['danger'], 'color': 'white',
                                     'border': 'none', 'borderRadius': '5px'}),
                ], style={'padding': '20px', 'textAlign': 'center'}),
                
            ], style={'padding': '20px', 'backgroundColor': colors['background']}),
            
            # Interval for auto-refresh
            dcc.Interval(
                id='auto-refresh',
                interval=5000,  # 5 seconds
                n_intervals=0
            ),
            
            # Hidden store for data
            dcc.Store(id='stored-data', data={'conditions': [], 'values': []})
            
        ], style={'fontFamily': 'Arial, sans-serif'})
    
    def _setup_callbacks(self):
        """Setup dashboard callbacks."""
        
        @self.app.callback(
            [Output('condition-display', 'children'),
             Output('condition-display', 'style'),
             Output('rul-display', 'children'),
             Output('rpn-display', 'children'),
             Output('rpn-display', 'style'),
             Output('status-display', 'children'),
             Output('status-display', 'style'),
             Output('recommendation-display', 'children'),
             Output('last-update', 'children'),
             Output('vibration-chart', 'figure'),
             Output('probability-chart', 'figure'),
             Output('temp-efficiency-chart', 'figure'),
             Output('npsh-chart', 'figure')],
            [Input('btn-normal', 'n_clicks'),
             Input('btn-bearing', 'n_clicks'),
             Input('btn-seal', 'n_clicks'),
             Input('btn-hydraulic', 'n_clicks'),
             Input('auto-refresh', 'n_intervals')]
        )
        def update_dashboard(n_normal, n_bearing, n_seal, n_hydraulic, n_intervals):
            """Update dashboard based on inputs."""
            
            ctx = callback_context
            
            # Determine which button was clicked
            if ctx.triggered:
                trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
                
                # Update state based on button
                if trigger_id == 'btn-normal':
                    self.current_state = self._simulate_condition('normal')
                elif trigger_id == 'btn-bearing':
                    self.current_state = self._simulate_condition('pre_bearing')
                elif trigger_id == 'btn-seal':
                    self.current_state = self._simulate_condition('pre_seal')
                elif trigger_id == 'btn-hydraulic':
                    self.current_state = self._simulate_condition('pre_hydraulic')
            
            # Generate charts
            vibration_fig = self._create_vibration_chart()
            probability_fig = self._create_probability_chart()
            temp_efficiency_fig = self._create_temp_efficiency_chart()
            npsh_fig = self._create_npsh_chart()
            
            # Determine colors based on condition
            condition = self.current_state['condition']
            rpn = self.current_state['rpn']
            
            if condition == 'normal':
                condition_color = '#00d9a5'  # green
            elif 'pre' in condition:
                condition_color = '#ffc107'  # yellow
            else:
                condition_color = '#dc3545'  # red
            
            if rpn < 100:
                rpn_color = '#00d9a5'  # green
            elif rpn < 200:
                rpn_color = '#ffc107'  # yellow
            else:
                rpn_color = '#dc3545'  # red
            
            status = "🟢" if rpn < 100 else "🟡" if rpn < 200 else "🔴"
            
            return (
                condition.upper(),
                {'color': condition_color, 'fontSize': '48px'},
                f"{self.current_state['rul']} days",
                f"{self.current_state['rpn']:.0f}",
                {'color': rpn_color, 'fontSize': '48px'},
                status,
                {'fontSize': '48px'},
                self.current_state['recommendation'],
                f"Last Update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                vibration_fig,
                probability_fig,
                temp_efficiency_fig,
                npsh_fig
            )
    
    def _simulate_condition(self, condition: str) -> Dict:
        """Simulate pump condition."""
        
        np.random.seed(datetime.now().microsecond)
        
        conditions = {
            'normal': {
                'vibration': (2.5, 0.5),
                'temperature': (42, 3),
                'efficiency': (82, 3),
                'npsh_margin': (5.5, 0.5),
                'rul': (120, 10),
                'rpn': (45, 10),
                'probs': [0.95, 0.02, 0.02, 0.01]
            },
            'pre_bearing': {
                'vibration': (5.5, 1.0),
                'temperature': (58, 5),
                'efficiency': (72, 4),
                'npsh_margin': (4.5, 0.8),
                'rul': (45, 10),
                'rpn': (145, 20),
                'probs': [0.15, 0.70, 0.10, 0.05]
            },
            'pre_seal': {
                'vibration': (4.0, 0.8),
                'temperature': (52, 4),
                'efficiency': (68, 5),
                'npsh_margin': (4.0, 1.0),
                'rul': (60, 15),
                'rpn': (130, 25),
                'probs': [0.10, 0.15, 0.65, 0.10]
            },
            'pre_hydraulic': {
                'vibration': (6.0, 1.2),
                'temperature': (62, 6),
                'efficiency': (65, 6),
                'npsh_margin': (2.0, 0.8),
                'rul': (30, 10),
                'rpn': (175, 25),
                'probs': [0.05, 0.10, 0.15, 0.70]
            }
        }
        
        params = conditions[condition]
        
        # Generate probabilities
        probs = np.array(params['probs'])
        probs = probs / probs.sum()
        
        return {
            'condition': condition,
            'probability': {
                'normal': probs[0],
                'pre_bearing': probs[1],
                'pre_seal': probs[2],
                'pre_hydraulic': probs[3]
            },
            'rul': int(np.random.normal(*params['rul'])),
            'rpn': max(10, int(np.random.normal(*params['rpn']))),
            'vibration': round(np.random.normal(*params['vibration']), 2),
            'temperature': round(np.random.normal(*params['temperature']), 1),
            'efficiency': round(np.random.normal(*params['efficiency']), 1),
            'npsh_margin': round(np.random.normal(*params['npsh_margin']), 2),
            'recommendation': self._get_recommendation(condition, params['rpn'][0])
        }
    
    def _get_recommendation(self, condition: str, rpn: float) -> str:
        """Get recommendation based on condition."""
        
        recommendations = {
            'normal': "✅ Normal operation. Continue routine monitoring. Next scheduled maintenance in 30 days.",
            'pre_bearing': "⚠️ WARNING: Bearing degradation detected. Plan for bearing replacement within 1-2 weeks. Increase vibration monitoring frequency.",
            'pre_seal': "⚠️ WARNING: Seal wear detected. Inspect mechanical seal during next planned shutdown. Prepare spare seal.",
            'pre_hydraulic': "🔴 CRITICAL: Cavitation detected. Reduce flow rate immediately. Check suction conditions and NPSH. Risk of impeller damage."
        }
        
        return recommendations.get(condition, "Monitor closely.")
    
    def _create_vibration_chart(self) -> go.Figure:
        """Create vibration trend chart."""
        
        # Generate sample data
        np.random.seed(42)
        times = pd.date_range(end=datetime.now(), periods=100, freq='5min')
        base_vib = 2.5
        vibration = base_vib + np.cumsum(np.random.randn(100) * 0.1)
        vibration = np.clip(vibration, 1, 10)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times, y=vibration,
            mode='lines',
            name='Vibration',
            line=dict(color='#e94560', width=2)
        ))
        
        # Add threshold line
        fig.add_hline(y=7.1, line_dash="dash", line_color="#dc3545",
                     annotation_text="ISO 10816 Threshold")
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#eaeaea'},
            margin={'l': 40, 'r': 40, 't': 20, 'b': 40},
            height=250,
            xaxis_title='Time',
            yaxis_title='Vibration (mm/s)'
        )
        
        return fig
    
    def _create_probability_chart(self) -> go.Figure:
        """Create probability distribution chart."""
        
        probs = self.current_state['probability']
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=list(probs.keys()),
            y=list(probs.values()),
            marker_color=['#00d9a5', '#ffc107', '#17a2b8', '#e94560'],
            text=[f'{v:.1%}' for v in probs.values()],
            textposition='auto'
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#eaeaea'},
            margin={'l': 40, 'r': 40, 't': 20, 'b': 40},
            height=250,
            yaxis_title='Probability',
            yaxis_tickformat='.0%'
        )
        
        return fig
    
    def _create_temp_efficiency_chart(self) -> go.Figure:
        """Create temperature and efficiency chart."""
        
        np.random.seed(42)
        times = pd.date_range(end=datetime.now(), periods=100, freq='5min')
        
        temp = 42 + np.cumsum(np.random.randn(100) * 0.5)
        temp = np.clip(temp, 30, 80)
        
        eff = 82 - np.cumsum(np.random.randn(100) * 0.2)
        eff = np.clip(eff, 50, 95)
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=times, y=temp, name="Temperature",
                      line=dict(color='#e94560', width=2)),
            secondary_y=True
        )
        
        fig.add_trace(
            go.Scatter(x=times, y=eff, name="Efficiency",
                      line=dict(color='#00d9a5', width=2)),
            secondary_y=False
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#eaeaea'},
            margin={'l': 40, 'r': 40, 't': 20, 'b': 40},
            height=250,
            legend=dict(orientation="h", y=1.1)
        )
        
        fig.update_yaxes(title_text="Efficiency (%)", secondary_y=False, 
                        range=[50, 100], secondary_y=False)
        fig.update_yaxes(title_text="Temperature (°C)", secondary_y=True)
        
        return fig
    
    def _create_npsh_chart(self) -> go.Figure:
        """Create NPSH margin chart."""
        
        np.random.seed(42)
        times = pd.date_range(end=datetime.now(), periods=100, freq='5min')
        
        npsh = 5.5 - np.cumsum(np.random.randn(100) * 0.05)
        npsh = np.clip(npsh, 0, 10)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times, y=npsh,
            mode='lines',
            name='NPSH Margin',
            fill='tozeroy',
            line=dict(color='#17a2b8', width=2),
            fillcolor='rgba(23, 162, 184, 0.3)'
        ))
        
        # Add NPSH required line
        fig.add_hline(y=3.0, line_dash="dash", line_color="#dc3545",
                     annotation_text="NPSH Required")
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#eaeaea'},
            margin={'l': 40, 'r': 40, 't': 20, 'b': 40},
            height=250,
            xaxis_title='Time',
            yaxis_title='NPSH Margin (m)'
        )
        
        return fig
    
    def run(self, host: str = '0.0.0.0', port: int = 8050, debug: Optional[bool] = None):
        """
        Run dashboard server.
        
        Parameters:
        -----------
        host : str
            Host address
        port : int
            Port number
        debug : bool, optional
            Debug mode override
        """
        debug = debug if debug is not None else self.debug
        
        print(f"\n{'='*60}")
        print(f"🌐 Dashboard starting at: http://{host}:{port}")
        print(f"{'='*60}\n")
        
        self.app.run_server(host=host, port=port, debug=debug)


def run_dashboard():
    """Run the dashboard."""
    dashboard = PumpDashboard(
        title="Digital Twin - Pump CP02-241-P9011B",
        debug=True
    )
    dashboard.run(host='0.0.0.0', port=8050)


if __name__ == "__main__":
    run_dashboard()
