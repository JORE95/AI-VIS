
import csv
import os
from pathlib import Path
import numpy as np
from dash import Dash, Input, MATCH, Output, State, ctx, dcc, html
import plotly.graph_objects as go
from PIL import Image
from io import BytesIO
from functools import lru_cache
import base64
from html import escape
from vit_dashboard.amin import register_views

ROOT = Path(__file__).resolve().parent / "vit_dashboard"
ANALYZED_LAYERS = (1, 6, 12)

if not (ROOT / "data.json").is_file():
    raise FileNotFoundError(
        f"Missing data in {ROOT}. Extract the entire DeiT_Dashboard.zip or run vit_dashboard/rebuild.py."
    )


@lru_cache(maxsize=32)
def _load(i):
    with Image.open(ROOT / "images" / f"{int(i):03d}.jpg") as im:
        return im.convert("RGB")

def photo(i):
    return _load(int(i)).copy()

def uri(im):
    stream = BytesIO()
    im.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")

# 1. Static model architecture
# --------------------------------------------------------------------------

SHAPES = {'Tiny': (192, 768, 3), 'Small': (384, 1536, 6), 'Base': (768, 3072, 12)}
CLASSES = ('Call', 'Dislike', 'Fist', 'Four', 'Like')
COLORS = ('#3268B1', '#CE6A24', '#14836A', '#C23E52', '#7F57B7')

# Shared typography and neutral tones for the SVG and Plotly figures.
INK, MUTED, GRID = '#302E2A', '#69655E', '#E7E3DC'
ACCENT, POSITIVE, NEGATIVE = '#A44528', '#286E63', '#AC4533'
FONT = 'Segoe UI, Helvetica Neue, Arial, sans-serif'


def architecture_svg(model, image_id, prediction, confidence, layer):
    """Build a responsive diagram, with no external assets or requests."""
    model = str(model).capitalize()
    hidden, mlp, heads = SHAPES[model]
    prediction = str(prediction).capitalize()
    pred = CLASSES.index(prediction)
    image_uri = uri(photo(image_id))
    ink, gray, white = INK, MUTED, '#FFFFFF'
    steel, arrows = '#CEC9BF', '#79746C'
    projection, analyzed = '#635F58', ACCENT
    p = []
    add = p.append

    def text(x, y, msg, size=21, color=ink, bold=False, align='middle', ident=''):
        add(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}" '
            f'dy=".34em" ' + (f'id="{ident}" ' if ident else '') + f'>{escape(str(msg))}</text>')

    def box(x, y, w, h, fill=white, edge=steel, r=10, lw=1.6, ident=''):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
            f'stroke="{edge}" stroke-width="{lw}"' + (f' id="{ident}"' if ident else '') + '/>')

    def path(d, color=gray, lw=2.2, arrow=False, ident='', opacity=1):
        a = ' marker-end="url(#arr)"' if arrow else ''
        i = f' id="{ident}"' if ident else ''
        add(f'<path d="{d}" stroke="{color}" stroke-width="{lw}" fill="none" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}"{a}{i}/>')

    def dot(x, y, r, color, edge=white):
        add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{edge}" stroke-width="1.7"/>')

    def block(y, name, detail, ident):
        box(833, y, 637, 50, white, steel, 7, 1.4, ident)
        text(853, y+25, name, 21, ink, True, 'start')
        text(1450, y+25, detail, 19, gray, False, 'end')

    add(f'<defs><image id="input" width="224" height="224" href="{image_uri}"/>'
        '<marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" '
        'markerUnits="strokeWidth"><path d="M0 0L8 4L0 8Z" fill="context-stroke"/></marker></defs>')
    # Output and classifier
    text(362, 35, 'Classification head', 26, ink, True)
    inputs = [69+23*i for i in range(8)]
    outputs = [63+44*i for i in range(5)]
    for j, yy in enumerate(outputs):
        for xx in inputs:
            path(f'M486 {xx}L205 {yy}', COLORS[j], 1.65 if j == pred else 1.15,
                 opacity=.63 if j == pred else .22)
    for yy in inputs:
        dot(486, yy, 7, projection)
    for j, (name, yy) in enumerate(zip(CLASSES, outputs)):
        if j==pred:
            dot(205, yy, 18, COLORS[j]+'35')
        dot(205, yy, 10, COLORS[j])
        text(176, yy, name, 23, COLORS[j], j==pred, 'end')
    text(348, 268, f'Linear head   {hidden} → 5', 20, gray)
    path('M780 104H508',arrows,2.7,True,'cls')
    text(645, 76, 'CLS token', 22, ink, True)
    text(645, 131, f'{hidden} features', 19, gray)
    text(53, 317, f'{prediction}   {float(confidence):.1%}', 29, COLORS[pred], True, 'start')
    text(53, 348, 'Predicted gesture', 18, gray, False, 'start')
    box(312, 300, 47, 39, projection, projection, 6)
    text(335.5, 319, 'W₂', 21, white, True)
    text(375, 320, 'Projection', 19, ink, False, 'start')
    box(502, 300, 47, 39, analyzed, analyzed, 6)
    text(525.5, 319, 'W₂', 21, white, True)
    text(565, 320, 'Analyzed W₂', 19, ink, False, 'start')
    path('M50 384H705',steel,1.5)
    # Patches are crops from the image, never synthetic thumbnails.
    text(189, 439, 'Input image', 24, ink, True)
    text(551, 439, 'Image patches', 24, ink, True)
    for n in (3,2,1):
        box(61-6*n,486-5*n,266,266,'#F1EFE9',steel,6)
    box(55,480,278,278,white,steel,7,1.8,'image-frame')
    add('<use href="#input" transform="translate(62 487) scale(1.1785714)"/>')
    box(413,480,278,278,white,steel,7,1.8,'patch-frame')
    for y in range(14):
        for x in range(14):
            add(f'<svg x="{420+x*19}" y="{487+y*19}" width="17" height="17" '
                f'viewBox="{16*x} {16*y} 16 16" overflow="hidden"><use href="#input"/></svg>')
    text(194,792,'224 × 224 × 3',21,gray)
    text(552,792,'196 patches of 16 × 16',21,gray)
    path('M344 619H401',arrows,2.7,True,'split')
    path('M700 619H736V791H774',arrows,2.6,True,'embed')
    # Embedding and normalised output tokens
    box(780,730,770,123,'#FAF8F4',steel,12,1.6,'embedding')
    text(805,757,'Patch embedding',23,ink,True,'start')
    path('M805 777H1524',steel,1.4)
    text(805,801,'Linear projection  +  CLS token  +  Position embedding',23,ink,True,'start')
    text(805,832,f'197 tokens × {hidden} features',19,gray,False,'start')
    path('M1150 729V693',arrows,2.7,True,'enter')
    box(780,36,770,96,'#FAF8F4',steel,12,1.6,'tokens')
    text(804,60,'Output tokens after LayerNorm',21,ink,True,'start')
    for idx, (x,w,t) in enumerate(((806,108,'CLS'),(935,115,'Patch 1'),(1070,115,'Patch 2'),
                                    (1205,115,'Patch 3'),(1390,135,'Patch 196'))):
        box(x,79,w,37,projection if not idx else white,projection if not idx else steel,6)
        text(x+w/2,97,t,18,white if not idx else gray,True)
    text(1355,96,'···',23,gray,True)
    path('M1150 172V135',arrows,2.6,True,'exit')
    # Repeated encoder structure and the twelve second MLP projections.
    box(780,173,770,517,'#F1EFE9',steel,12)
    text(806,201,f'DeiT-{model} encoder',25,ink,True,'start')
    text(1522,201,'12 transformer blocks',20,gray,False,'end','step')
    path('M806 222H1524',steel,1.4)
    block(601,'Multi-head self-attention',f'LayerNorm  /  {heads} heads','attn')
    block(499,'Linear expansion',f'LayerNorm  /  {hidden} → {mlp}','expand')
    block(430,'GELU activation',f'{mlp:,} neurons','gelu')
    path('M1150 689V654',arrows,2,True,'attentionIn')
    path('M1150 601V590',arrows,1.7,True,'attentionOut')
    path('M1150 668H1515V575H1165',arrows,1.9,True,'skip1')
    path('M1150 561V551',arrows,1.7,True,'mlpIn')
    path('M1150 499V481',arrows,1.7,True,'mlpMid')
    path('M1150 430V408',arrows,1.7,True,'mlpOut')
    path('M1150 556H1515V245H1165',arrows,1.9,True,'skip2')
    path('M1150 273V260',arrows,1.7,True,'projectOut')
    path('M1150 231V175',arrows,2,True,'final')
    for yy in (245,575):
        dot(1150,yy,13,white,arrows)
        text(1150,yy-1,'+',21,ink,True)
    box(812,273,676,132,white,steel,8,1.6,'proj')
    text(830,298,'Linear projection by block',22,ink,True,'start')
    text(1469,298,f'{mlp} → {hidden}',21,gray,True,'end')
    for idx in range(1,13):
        x=827+(idx-1)*54.5
        selected = idx in ANALYZED_LAYERS
        text(x+23.5,327,f'L{idx}',17,analyzed if selected else gray,selected)
        if idx == layer:
            box(x-3,341,53,51,'none',ink,8,2.6,'focus-ring')
        fill = analyzed if selected else projection
        box(x,345,47,43,fill,fill,5,1)
        text(x+23.5,366,'W₂',21,white,True)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 880" '
           f'font-family="{FONT}">' + ''.join(p) + '</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")

# 2. Neuron comparison
# --------------------------------------------------------------------------


def build_neurons():
    """Compare W2 inputs across layers and models.
    Read the class means and spatial maps from vit_dashboard/data.json.
    """
    import base64
    import json
    from pathlib import Path

    from dash import Input, Output, State, ctx, dcc, html
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    DATA = json.loads((ROOT / 'data.json').read_text(encoding='utf-8'))
    NAMES = DATA['classes']
    MODELS = {m['name'].lower(): m for m in DATA['models']}
    BLUE_RED = ['#103967', '#266AAA', '#74ADCF', '#C0DBEC', '#F9F9F6',
                '#F8CCB6', '#ED8976', '#C33946', '#811130']
    CONFIG = dict(displaylogo=False, displayModeBar='hover', responsive=True,
                  modeBarButtonsToRemove=['lasso2d', 'select2d', 'zoom2d', 'pan2d', 'autoScale2d',
                                          'zoomIn2d', 'zoomOut2d', 'resetScale2d'],
                  toImageButtonOptions={'scale': 3, 'format': 'png'})


    def _graph(name, label):
        return dcc.Graph(id='nr-' + name, config={**CONFIG, 'toImageButtonOptions':
                         {**CONFIG['toImageButtonOptions'], 'filename': 'ViT_' + label}},
                         className='nr-graph', clear_on_unhover=True)


    def _toggle(label, key, values, start):
        return html.Div([html.Span(label, className='nr-label'),
                         dcc.RadioItems(id='nr-'+key, options=[{'label': a, 'value': b} for a,b in values],
                                        value=start, inline=True, className='nr-switch')])


    def layout():
        comparison = [
            html.Div([
                _toggle('Models', 'models', [('All', 'all'), ('Selected', 'focus')], 'all'),
                _toggle('Layers', 'layers', [('All', 'all'), ('Selected', 'focus')], 'all'),
                _toggle('Neurons per gesture', 'top', [(str(k), k) for k in (5,15,30)], 15),
                html.Div([html.Span('Preferred gesture', className='nr-label'),
                          dcc.Dropdown(id='nr-gesture', options=[
                            {'label': 'All gestures', 'value': 'all'}] +
                            [{'label': n, 'value': n} for n in NAMES],
                            value='all', searchable=False, clearable=False,
                            style={'minWidth':'155px'})])
            ], className='nr-controls'),
            html.Div([
                html.Span('Mean activation (z-score)'),
                html.Div([html.Span('−2'), html.Div(className='nr-scale'), html.Span('+2')], className='nr-key')
            ], className='nr-sub'),
            html.Div(html.Div(_graph('compare', 'activation_patterns'), id='nr-chart-size', className='nr-chart nr-wide'),
                     className='nr-scroll'),
        ]
        details = [
            html.Div([
                html.H3(id='nr-context'),
                html.Button('Reset selection', id='nr-reset', n_clicks=0, className='nr-reset')
            ], className='nr-heading'),
            html.Div([
                html.Div([html.H4('Spatial activation patterns'),

                          _graph('space', 'spatial_activations'),
                          html.Div([html.Span('Lower'),html.Div(className='nr-viridis'), html.Span('Higher')],className='nr-key nr-vkey')
                          ],className='nr-side'),
                html.Div([html.H4('Neuron preference by gesture'),

                          _graph('pref', 'neuron_preferences')], className='nr-side'),
            ], className='nr-bottom'),

        ]
        return html.Section([
            fold_panel("neuron-comparison", "Class-selective neurons", comparison),
            fold_panel("neuron-details", "Neuron details", details),
        ], className="neurons")


    def _layer(m, l):
        return next(row for row in m['layers'] if int(row['layer']) == int(l))


    def _base(fig, height, margin):
        fig.update_layout(template='none', height=height, autosize=True,
                          margin=dict(l=margin[0],r=margin[1],t=margin[2],b=margin[3]),
                          font=dict(family=FONT,size=13,color=INK), showlegend=False,
                          paper_bgcolor='white', plot_bgcolor='white', dragmode=False,
                          hoverlabel=dict(bgcolor=INK,font=dict(color='white',family=FONT,size=13),
                                          bordercolor='white',align='left'))
        fig.update_xaxes(showgrid=False, zeroline=False, fixedrange=True)
        fig.update_yaxes(showgrid=False, zeroline=False, fixedrange=True)


    def scope(model, layer, model_scope, layer_scope, gesture):
        model=MODELS[str(model).lower()]
        models=list(MODELS.values()) if model_scope=='all' else [model]
        layer_ids = ANALYZED_LAYERS if layer_scope == 'all' else (layer,)
        gs=list(range(len(NAMES))) if gesture=='all' else [NAMES.index(gesture)]
        return models, layer_ids, gs

    def comparison(model, layer, model_scope, layer_scope, top, gesture):
        models, layer_ids, gs = scope(model, layer, model_scope, layer_scope, gesture)
        rows,cols=len(models),len(layer_ids)
        fig=make_subplots(rows=rows,cols=cols,horizontal_spacing=.025,
                          vertical_spacing=.115 if rows==3 else 0)
        _base(fig, 535 if rows==3 else 285, (161,10,57,9))
        fig.update_layout(coloraxis=dict(colorscale=BLUE_RED,cmin=-2,cmax=2,showscale=False))
        for i,m in enumerate(models):
            for j,l in enumerate(layer_ids):
                layer_data=_layer(m,l)
                groups=[layer_data['groups'][k][:top] for k in gs]
                neurons=[(k,n) for k,group in zip(gs,groups) for n in group]
                values=[[n['z'][a] for k,n in neurons] for a in range(len(NAMES))]
                details=[[[m['name'],l,n['id'],NAMES[k],NAMES[a],n['mean'][a],n['sel']]
                          for k,n in neurons] for a in range(len(NAMES))]
                fig.add_trace(go.Heatmap(z=values,customdata=details,coloraxis='coloraxis',
                             hovertemplate=('<b>%{customdata[0]} · Layer %{customdata[1]} · #%{customdata[2]}</b>'
                                            '<br>Preferred gesture: %{customdata[3]}'
                                            '<br>True gesture: %{customdata[4]}'
                                            '<br>Mean activation: %{customdata[5]:.4f}'
                                            '<br>Standardized mean: %{z:+.3f} z'
                                            '<br>Preference contrast: %{customdata[6]:.4f}<extra></extra>')),
                              row=i+1,col=j+1)
                idx=i*cols+j+1
                X='x'+(str(idx) if idx>1 else '')
                Y='y'+(str(idx) if idx>1 else '')
                domx,domy=X+' domain',Y+' domain'
                starts,centers=[],[]
                k=0
                for group in groups:
                    if k:starts.append(k-.5)
                    centers.append(k+(len(group)-1)/2)
                    k+=len(group)
                for x in starts:
                    fig.add_shape(type='line',xref=X,yref=domy,x0=x,x1=x,y0=0,y1=1,
                                  line=dict(color='white',width=3))
                fig.update_xaxes(row=i+1,col=j+1,range=[-.5,len(neurons)-.5],side='top',
                                 tickmode='array',tickvals=centers,ticktext=[NAMES[k] for k in gs],
                                 ticks='',tickangle=0,tickfont=dict(size=11,color=MUTED))
                fig.update_yaxes(row=i+1,col=j+1,range=[4.5,-.5],tickmode='array',tickvals=list(range(5)),
                                 ticktext=[g+'  ' for g in NAMES],showticklabels=j==0,
                                 ticks='',tickfont=dict(size=12,color=MUTED))
                def note(x,y,label,anchor,px,py,size,color):
                    fig.add_annotation(xref=domx,yref=domy,x=x,y=y,xanchor=anchor,yanchor='middle',
                        xshift=px,yshift=py,text=label,showarrow=False,
                        font=dict(size=size,color=color,family=FONT),align='left')
                note(0,1,f'<b>Layer {l}</b>','left',-1,31,14,INK)
                note(1,1,f'Mean peak z  <b>{layer_data["score"]:.2f}</b>','right',1,31,13,ACCENT)
                if j==0:
                    note(0,.5,'<b>'+m['name']+'</b>','left',-158,23,20,INK)
                    note(0,.5,f'{m["width"]:,} neurons','left',-158,-1,12,MUTED)
                    note(0,.5,f'{m["correct"]/DATA["n"]:.1%} correct','left',-158,-21,12,POSITIVE)
        return fig

    def spatial(rows, selected=None):
        n=len(rows)
        fig=make_subplots(rows=n,cols=1,vertical_spacing=.016)
        _base(fig, 600, (68,12,30,4))
        for k,obj in enumerate(rows):
            raw=base64.b64decode(obj['maps'])
            assert len(raw)==980, 'Each spatial response needs five 14 by 14 grids.'
            lo,hi=obj['lo'],obj['hi']
            values=[[raw[196*j+14*r+c]/255 for j in range(5) for c in range(14)]
                    for r in range(14)]
            custom=[[[NAMES[j],r+1,c+1,lo+values[r][14*j+c]*(hi-lo)]
                      for j in range(5) for c in range(14)] for r in range(14)]
            fig.add_trace(go.Heatmap(z=values,zmin=0,zmax=1,colorscale='Viridis',
                         showscale=False,customdata=custom,
                         hovertemplate=('<b>Neuron #'+str(obj['id'])+' · '+NAMES[k]+'</b><br>True gesture: %{customdata[0]}'
                            '<br>Patch row %{customdata[1]}, column %{customdata[2]}'
                            '<br>Mean activation ≈ %{customdata[3]:.4f}'
                            '<br>Relative intensity: %{z:.1%}<extra></extra>')),row=k+1,col=1)
            fig.update_xaxes(row=k+1,col=1,range=[-.5,69.5],side='top',showticklabels=k==0,
                             tickvals=[6.5+j*14 for j in range(5)],ticktext=NAMES,
                             tickangle=0,tickfont=dict(size=12,color=INK),ticks='')
            label = f"{NAMES[k]}<br>#{obj['id']}"
            if selected==obj['id']: label='<b>'+label+'</b>'
            fig.update_yaxes(row=k+1,col=1,range=[13.5,-.5],tickvals=[6.5],
                             ticktext=[label],ticks='',ticklabelstandoff=6,
                             tickfont=dict(size=12,color=ACCENT if selected==obj['id'] else INK))
            suffix=str(k+1) if k else ''
            for j in range(1,5):
                fig.add_shape(type='line',xref='x'+suffix,yref='y'+suffix+' domain',
                              x0=j*14-.5,x1=j*14-.5,y0=0,y1=1,line=dict(color='white',width=4))
        return fig


    def preferences(m,layer):
        counts=layer["counts"]
        shares=[n/m["width"] for n in counts]
        fig=go.Figure(go.Bar(x=NAMES,y=counts,marker_color=COLORS,width=.75,
                customdata=shares,texttemplate='<b>%{y:,}<br>(%{customdata:.1%})</b>',
                textposition='inside',insidetextanchor='middle',textangle=0,
                textfont=dict(size=14,color='white'),
                hovertemplate='<b>%{x}</b><br>%{y:,} neurons (%{customdata:.1%})<extra></extra>'))
        _base(fig, 620, (59,10,37,44))
        fig.update_layout(uniformtext=dict(minsize=10,mode='show'))
        fig.update_yaxes(range=[0,max(counts)*1.25],title_text="Neurons",title_font_size=12,
                         gridcolor=GRID,showgrid=True,ticks='')
        fig.update_xaxes(ticks='',tickangle=0,tickfont=dict(size=12))
        fig.add_hline(y=m["width"]/5,line_dash='dash',line_color=MUTED,line_width=1.5,layer='below')
        fig.add_annotation(x=1,y=1,xref='paper',yref='paper',xanchor='right',yanchor='bottom',
                           text='Uniform distribution · 20%',showarrow=False,
                           font=dict(color=MUTED,size=11))
        return fig


    def detail(model,layer,chosen=None):
        m=MODELS[str(model).lower()]
        src=_layer(m,layer)
        # Each group is ranked within one preferred gesture. Keep the row order
        # fixed when a user inspects a different neuron from one group.
        examples = [
            next((obj for obj in group if obj["id"] == chosen), group[0])
            for group in src["groups"]
        ]
        selected = any(obj["id"] == chosen for obj in examples)
        title=f"{m['name']}  /  Layer {layer}  /  {m['width']:,} neurons"
        if selected: title+=f"  /  Selected neuron #{chosen}"
        return title,spatial(examples,chosen),preferences(m,src)


    def register(app):
        @app.callback(Output('nr-compare','figure'), Output('nr-chart-size','className'),
                      Input('model','value'), Input('focus-layer','value'),
                      Input('nr-models','value'), Input('nr-layers','value'),
                      Input('nr-top','value'), Input('nr-gesture','value'))
        def update_chart(model, layer, model_scope, layer_scope, top, gesture):
            css = 'nr-chart nr-wide' if layer_scope == 'all' else 'nr-chart'
            return comparison(model, layer, model_scope, layer_scope, top, gesture), css

        @app.callback(Output('nr-context','children'),Output('nr-space','figure'),Output('nr-pref','figure'),
                      Input('model','value'), Input('focus-layer','value'), Input('nr-compare','clickData'),
                      Input('nr-reset','n_clicks'), Input('nr-models','value'), Input('nr-layers','value'),
                      Input('nr-top','value'), Input('nr-gesture','value'))
        def update_detail(model, layer, click, reset, model_scope, layer_scope, top, gesture):
            if ctx.triggered_id == 'nr-compare' and click and click.get('points'):
                point = click['points'][0]
                # Dash can omit customdata on heatmap clicks. Each trace is one
                # model/layer pair, and x indexes its ordered neuron columns.
                models, layers, classes = scope(model, layer, model_scope, layer_scope, gesture)
                row, col = divmod(int(point['curveNumber']), len(layers))
                if 0 <= row < len(models):
                    source = _layer(models[row], layers[col])
                    columns = [n for k in classes for n in source['groups'][k][:top]]
                    x = int(point['x'])
                    if 0 <= x < len(columns):
                        return detail(models[row]['name'], layers[col], columns[x]['id'])
            return detail(model, layer)

    return layout, register


# 3. Gradient localization
# --------------------------------------------------------------------------


def build_grad_view():
    """Dash views for the Grad-CAM++ and gradient maps generated by gradients.py."""
    from vit_dashboard.gradient_geometry import align_gradient_boxes
    from functools import lru_cache
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageDraw
    from dash import Input, Output, dcc, html
    import plotly.graph_objects as go


    GESTURES = ("Call", "Dislike", "Fist", "Four", "Like")
    DIAGONAL = np.hypot(224, 224)
    FLEX = {"display": "flex", "alignItems": "center", "gap": "12px", "flexWrap": "wrap"}

    SMALL = {"fontSize": "13px", "lineHeight": "1.5", "color": MUTED, "margin": "6px 0 12px"}
    PHOTO = {"width": "100%", "height": "auto", "display": "block", "borderRadius": "5px"}
    CAPTION = {"fontSize": "13px", "fontWeight": "600", "marginBottom": "7px", "color": INK}


    @lru_cache(maxsize=3)
    def _load(model):
        path = ROOT / f"grad_{model.lower()}.npz"
        if not path.is_file():
            path = path.parent / "data" / path.name
        with np.load(path, allow_pickle=False) as data:
            return align_gradient_boxes({key: data[key] for key in data.files})


    def _enlarge(values):
        return np.asarray(Image.fromarray(values.astype("float32")).resize(
            (224, 224), Image.Resampling.BILINEAR))


    def _overlay(image, values, hot=False):
        """Match the notebook's local contrast scaling and 50% blend."""
        field = _enlarge(values)
        low = 0 if hot else field.min()
        scale = float(field.max() - low)
        if scale <= 0:
            return image.copy()
        t = ((field - low) / scale)[..., None]
        if hot:
            rgb = (t - np.array([0, .365, .746])) / np.array([.365, .381, .254])
        else:
            rgb = 1.5 - np.abs(4*t - np.array([3, 2, 1]))
        combined = .5 * np.asarray(image) + 127.5 * np.clip(rgb, 0, 1)
        return Image.fromarray(combined.round().astype(np.uint8))


    def _annotate(overlay, data, i):
        # Draw at double resolution to preserve separate marker shapes on the slide.
        out = overlay.resize((448, 448), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(out)
        if np.isfinite(data["bbox"][i]).all():
            x, y, w, h = 2 * data["bbox"][i]
            draw.rectangle((x, y, x + w, y + h), outline="#5183FF", width=3)
            x, y = 2 * data["box_center"][i]
            draw.ellipse((x-5, y-5, x+5, y+5), fill="#FA3344", outline="white", width=2)
        for name, color, arms in [
            ("centroid", "#14F5FD", [(7, 7), (7, -7)]),
            ("peak", "#83FF36", [(9, 0), (0, 9)]),
        ]:
            x, y = 2 * data[name][i]
            for width, stroke in [(6, "#142539"), (3, color)]:
                for a, b in arms:
                    draw.line((x-a, y-b, x+a, y+b), fill=stroke, width=width)
        return out


    def _density_peaks(fields):
        """Match gradients.py: bilinear resize to 224², then a valid 15² mean filter."""
        side, window = 224, 15
        patches = fields.shape[-1]
        # A separable filter lets us combine resizing and averaging in one
        # matrix per axis, without adding torch to the dashboard dependencies.
        coords = ((np.arange(side) + .5) * patches / side - .5).clip(0, patches - 1)
        linear = np.maximum(0, 1 - np.abs(coords[:, None] - np.arange(patches)))
        weights = np.lib.stride_tricks.sliding_window_view(linear, window, axis=0).mean(-1)
        peaks = np.empty((len(fields), 2), dtype=float)
        for i, field in enumerate(fields):
            density = weights @ field @ weights.T
            y, x = np.unravel_index(density.argmax(), density.shape)
            peaks[i] = x + window // 2, y + window // 2
        return peaks


    @lru_cache(maxsize=3)
    def _localization_counts(model):
        data = _load(model)
        boxes = data["bbox"]
        valid = np.isfinite(boxes).all(axis=1)
        correct = data["pred"] == data["truth"]
        low = boxes[:, :2]
        high = low + boxes[:, 2:]

        def hits(points):
            return ((low <= points) & (points <= high)).all(axis=1)

        def count(inside, mask):
            return int((inside & mask).sum()), int(mask.sum())

        cam = data["cam"].mean(axis=1, dtype=np.float64)
        cam_hits = hits(_density_peaks(cam)) & (np.ptp(cam, axis=(1, 2)) > 0)
        gradient_hits = hits(data["peak"])
        return {
            "cam": count(cam_hits, valid),
            "magnitude": count(gradient_hits, valid),
            "correct": count(gradient_hits, valid & correct),
            "incorrect": count(gradient_hits, valid & ~correct),
        }


    def _hit_chart(view):
        counts = [_localization_counts(model) for model in SIZES]
        if view == "methods":
            series = [("cam", "Grad-CAM++", "#46658D"), ("magnitude", "Gradient magnitude", POSITIVE)]
            title = "How often does the peak fall inside the hand box?"
            totals = {row["magnitude"][1] for row in counts}
            sample = f"{totals.pop()} annotated images per model" if len(totals) == 1 else "Annotated images only"
            caption = f"{sample}. For both methods, we average the 12 layer maps before locating the peak."
        else:
            series = [("correct", "Correct", POSITIVE), ("incorrect", "Incorrect", NEGATIVE)]
            title = "Hand localization by prediction outcome"
            caption = "Gradient magnitude among correct or incorrect predictions."

        fig = go.Figure()
        for key, label, color in series:
            pairs = [row[key] for row in counts]
            fig.add_bar(
                name=label, x=[f"DeiT-{m}" for m in SIZES], marker_color=color,
                y=[hits / total if total else None for hits, total in pairs],
                customdata=pairs, textposition="outside", textangle=0, cliponaxis=False,
                text=[f"<b>{hits/total:.1%}</b><br>{hits}/{total}" if total else "" for hits, total in pairs],
                textfont=dict(size=13, color=INK),
                hovertemplate=("<b>%{x} · %{fullData.name}</b><br>Peak inside hand box: %{y:.1%}"
                               "<br>%{customdata[0]} of %{customdata[1]} images<extra></extra>"),
            )
        fig.update_layout(
            template="none", autosize=True, barmode="group", bargap=.26, bargroupgap=.07,
            paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=72, r=10, t=30, b=78),
            font=dict(family=FONT, size=13, color=INK),
            legend=dict(orientation="h", x=.5, xanchor="center", y=-.12, yanchor="top"),
            xaxis=dict(fixedrange=True, showgrid=False, tickangle=0),
            yaxis=dict(range=[0, 1], dtick=.2, tickformat=".0%", fixedrange=True,
                       title=dict(text="Peaks inside the hand box", font=dict(size=12), standoff=8),
                       gridcolor=GRID, zerolinecolor="#CEC9BF", tickfont=dict(color=MUTED)),
            hoverlabel=dict(bgcolor="white", bordercolor=MUTED, font=dict(family=FONT, color=INK)),
        )
        return fig, title, caption


    def _figure(data):
        correct = data["pred"] == data["truth"]
        valid = np.isfinite(data["peak_dist"]) & np.isfinite(data["centroid_dist"])
        fig = go.Figure()
        for title, mask, color in [("Incorrect", ~correct & valid, NEGATIVE), ("Correct", correct & valid, POSITIVE)]:
            means = [float(data[key][mask].mean()) if mask.any() else np.nan
                     for key in ("peak_dist", "centroid_dist")]
            fig.add_bar(name=f"{title} · {mask.sum()}", x=["Density peak", "Gradient centroid"], y=means,
                        marker_color=color, cliponaxis=False,
                        text=[f"<b>{v:.1f} px</b><br>{v/DIAGONAL:.1%}" if np.isfinite(v) else "" for v in means],
                        textposition="outside", textfont=dict(size=12, color=INK),
                        hovertemplate="%{x}<br>%{y:.2f} px<extra>%{fullData.name}</extra>")
        ymax = float(np.nanmax([trace.y for trace in fig.data]))
        fig.update_layout(
            template="none", autosize=True, barmode="group", bargap=.32, bargroupgap=.05,
            paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=52, r=12, t=20, b=70),
            font=dict(family=FONT, size=13, color=INK),
            legend=dict(orientation="h", x=.5, xanchor="center", y=-.085, yanchor="top"),
            xaxis=dict(fixedrange=True, showgrid=False, tickfont=dict(size=13)),
            yaxis=dict(range=[0, ymax*1.3], title="Mean distance (px)", gridcolor=GRID,
                       zerolinecolor="#CEC9BF", fixedrange=True, tickfont=dict(color=MUTED)),
        )
        return fig


    def _legend(symbol, name, color):
        return html.Span([html.B(symbol, style={"color": color, "fontSize": "17px",
                                                 "marginRight": "4px"}), name])


    def _sample(data, i, model):
        source = photo(i)
        overlay = _annotate(_overlay(source, data["avg"][i], hot=True), data, i)
        truth, pred = GESTURES[data["truth"][i]], GESTURES[data["pred"][i]]
        parts = [
            html.P([f"Image #{i:03d}  ·  Dataset label {truth}  ·  ",
                    html.Strong(f"{model} predicts {pred} ({data['confidence'][i]:.1%})",
                                style={"color": POSITIVE if truth == pred else NEGATIVE})], style=SMALL),
            html.Img(src=uri(overlay), alt=f"Mean gradient across 12 layers for image #{i:03d}",
                     style=PHOTO),
        ]
        maximum = float(_enlarge(data["avg"][i]).max())
        parts.append(html.Div([html.Span("Mean relative magnitude"), html.Span("0"),
                               html.Span(style={"height": "9px", "flex": "1", "minWidth": "62px",
                                                "border": "1px solid " + GRID, "borderRadius": "2px",
                                                "background": "linear-gradient(90deg,black,#f00 36.5%,#ff0 74.6%,white)"}),
                               html.Span(f"{maximum:.4f}")], style={**FLEX, **SMALL, "margin": "8px 0 0"}))
        has_box = np.isfinite(data["bbox"][i]).all()
        legend = [_legend("●", "Box center", "#D92836")] if has_box else []
        legend += [_legend("×", "Centroid", "#007C99"), _legend("+", "Density peak", "#358321")]
        parts.append(html.Div(legend, style={**FLEX, **SMALL, "margin": "8px 0 3px"}))
        if has_box:
            distances = [f"Peak {data['peak_dist'][i]:.1f} px", f"Centroid {data['centroid_dist'][i]:.1f} px"]
            parts.append(html.Div("Distance to box center  ·  " + "  ·  ".join(distances),
                                  style={**CAPTION, "margin": "0"}))
        else:
            parts.append(html.Div("No matching gesture box", style=SMALL))
        return parts


    def _tiles(data, i, metric):
        source = photo(i)
        name = "Grad-CAM++" if metric == "cam" else "Gradient magnitude"
        tiles = []
        for layer, values in enumerate(data[metric][i], 1):
            blank = float(np.ptp(values)) == 0
            label = f"Layer {layer}" + (" · no contrast" if blank else "")
            alt = f"{name}, {label}"
            tiles.append(html.Div([html.Div(label, style=CAPTION),
                                   html.Img(src=uri(_overlay(source, values)), alt=alt, style=PHOTO)],
                                  style={"minWidth": 0}))
        return tiles


    def layout():
        overview = html.Div([
            html.Div([
                html.H3(id="gr-title"),
                switch("gr-view", [("Method comparison", "methods"),
                                   ("Prediction correctness", "outcome"),
                                   ("Distance", "distance")], "methods"),
                html.P(id="gr-caption", style=SMALL),
                html.Div(dcc.Graph(id="gr-bars", responsive=True,
                            config={"displaylogo": False, "displayModeBar": "hover",
                                    "toImageButtonOptions": {"filename": "gradient_localization", "scale": 3}}),
                         className="gr-plot"),
                html.Div("The peak is the center of the 15 × 15 px region with the highest mean value.",
                         className="muted gr-peak-note"),
            ], className="card gr-outcome"),
            html.Div([
                html.H3("Gradient magnitude · 12-layer mean"),
                html.Div(id="gr-sample"),
            ], id="gr-example", className="card gr-image", hidden=True),
        ], className="gr-overview")
        mode = dcc.RadioItems(id="gr-mode", value="cam", inline=True, className="seg",
                              options=[{"label": "Grad-CAM++", "value": "cam"},
                                       {"label": "Gradient magnitude", "value": "maps"}])
        layers = [
            html.Div([
                html.Span("Low"), html.Span(style={
                    "height": "9px", "width": "108px", "borderRadius": "2px",
                    "background": "linear-gradient(90deg,#000080,#0055ff,#02e8ff,#95ff67,#ffbd00,#e50000,#800000)"}),
                html.Span("High")], style={**FLEX, **SMALL, "margin": "12px 0 18px"}),
            html.Div(id="gr-grid", className="grid12"),
        ]
        return html.Section([
            fold_panel("gradient-overview", "Gradient overview", overview, row=True),
            fold_panel("gradient-layers", "Layer maps", layers, mode),
        ], className="gradient-view")


    def register(app):
        @app.callback(Output("gr-sample", "children"), Output("gr-grid", "children"),
                      Input("model", "value"), Input("image-id", "value"), Input("gr-mode", "value"))
        def render_image(model, image_id, metric):
            data, i = _load(model), int(image_id or 0)
            return _sample(data, i, model), _tiles(data, i, metric)

        @app.callback(Output("gr-bars", "figure"), Output("gr-title", "children"),
                      Output("gr-caption", "children"), Output("gr-example", "hidden"),
                      Input("model", "value"), Input("gr-view", "value"))
        def render_summary(model, view):
            if view != "distance":
                return (*_hit_chart(view), True)
            data = _load(model)
            valid = np.isfinite(data["peak_dist"]).sum()
            caption = (f"DeiT-{model} · {valid} of {len(data['truth'])} test images with a gesture box. "
                       "We average gradient magnitude across 12 layers, then measure the distance from the "
                       "peak and centroid to the center of the hand box. Percentages refer to the image diagonal.")
            return _figure(data), "Gradient magnitude · Distance by prediction outcome", caption, False

    return layout, register


# 4. Attention analysis
# --------------------------------------------------------------------------


def build_attn_view():
    """Views of per-layer CLS attention and its proximity to the annotated gesture."""
    from functools import lru_cache

    import numpy as np
    from PIL import Image, ImageDraw
    from dash import dcc, html, Input, Output
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots


    MODELS = ("Base", "Small", "Tiny")
    LAYERS = list(range(1, 13))
    GESTURES = ("Call", "Dislike", "Fist", "Four", "Like")
    CFG = dict(displaylogo=False, responsive=True, displayModeBar="hover",
               modeBarButtonsToRemove=["select2d", "lasso2d"],
               toImageButtonOptions={"scale": 3, "format": "png"})
    FLEX = dict(display="flex", justifyContent="space-between", alignItems="center",
                gap="12px", flexWrap="wrap")
    # Perceptually ordered dark purple → orange → yellow. No extra rendering dependency.
    PALETTE = np.array([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129],
                        [183, 55, 121], [229, 80, 100], [251, 135, 97], [254, 194, 135],
                        [252, 253, 191]])
    LUT = np.stack([np.interp(np.linspace(0, 8, 256), np.arange(9), ch)
                    for ch in PALETTE.T], axis=1).astype(np.float32)
    Y, X = np.indices((224, 224), dtype=np.float32)


    @lru_cache(maxsize=3)
    def _load(model):
        with np.load(ROOT / f"attn_{model.lower()}.npz", allow_pickle=False) as data:
            return {key: data[key] for key in data.files}


    def _overlay(image, record, i, j, mode):
        """Use pixel-space moments for the Gaussian, original 14 × 14 weights for CLS."""
        cx, cy = record["centers"][i, j]
        if mode == "density":
            xx, yy = X - cx, Y - cy
            inv = np.linalg.pinv(record["cov"][i, j])
            heat = np.exp(-0.5 * (inv[0, 0] * xx**2 + 2 * inv[0, 1] * xx * yy + inv[1, 1] * yy**2))
        else:
            heat = record["maps"][i, j].repeat(16, 0).repeat(16, 1)
        heat = heat / max(float(heat.max()), 1e-12)
        alpha = 0.30 + 0.35 * heat[..., None]
        blend = (1 - alpha) * image + alpha * LUT[(heat * 255).astype(np.uint8)]
        overlay = Image.fromarray(blend.clip(0, 255).astype(np.uint8))
        if mode != "density":
            return uri(overlay)
        draw = ImageDraw.Draw(overlay)
        if np.isfinite(record["dist"][i, j]):
            x, y, w, h = record["bbox"][i]
            bx, by = record["box_center"][i]
            draw.rectangle((x, y, x + w, y + h), outline="#00E0FF", width=2)
            n = max(1, round(float(record["dist"][i, j]) / 6))
            for t in np.arange(n) / n:
                u = t + 0.55 / n
                draw.line((cx + t * (bx - cx), cy + t * (by - cy),
                           cx + u * (bx - cx), cy + u * (by - cy)), fill="white", width=2)
            _cross(draw, bx, by, False, "#61FF65")
        _cross(draw, cx, cy, True, "#FF3752")
        return uri(overlay)


    def _cross(draw, x, y, diagonal, color):
        for dx, dy in ([(5, 5), (5, -5)] if diagonal else [(6, 0), (0, 6)]):
            for width, ink in ((4, "#17283B"), (2, color)):
                draw.line((x - dx, y - dy, x + dx, y + dy), fill=ink, width=width)


    @lru_cache(maxsize=6)
    def _cards(model, i, mode):
        r = _load(model)
        image = np.asarray(photo(i), dtype=np.float32)
        cards = []
        valid = np.isfinite(r["dist"][i]).all()
        closest = int(np.argmin(r["dist"][i])) if valid and mode == "density" else -1
        for j in range(len(LAYERS)):
            d = r["dist"][i, j]
            title = f"Layer {j + 1}"
            if mode == "density":
                caption = f"{d:.2f} px  ·  {d / np.hypot(224, 224):.1%} of diagonal" if valid else "No matching box"
            else:
                caption = f"Peak patch weight  {r['maps'][i, j].max():.2%}"
            cards.append(html.Div([
                html.Div([html.Strong(title), html.Span("Closest", style={"color": POSITIVE, "fontWeight": 700})
                          if j == closest else None], style={**FLEX, "fontSize": "14px", "marginBottom": "8px"}),
                html.Img(src=_overlay(image, r, i, j, mode), alt=f"DeiT-{model}, {title}, {mode}. {caption}",
                         style={"width": "100%", "aspectRatio": "1", "display": "block", "borderRadius": "6px"}),
                html.Div(caption, className="muted", style={"fontSize": "12px", "marginTop": "8px"})
            ], style={"padding": "9px", "borderRadius": "10px", "minWidth": 0,
                      "border": "1px solid " + (POSITIVE if j == closest else GRID),
                      "background": "#EEF6F2" if j == closest else "#FCFBF8"}))
        return cards


    @lru_cache(maxsize=1)
    def _summary():
        result = {}
        for model in MODELS:
            r = _load(model)
            valid = np.isfinite(r["dist"]).all(axis=1)
            dist = r["dist"][valid]
            correct = (r["truth"] == r["pred"])[valid]
            # Point-biserial r is Pearson r with a binary variate. Proximity = negative distance.
            corr = np.corrcoef(correct.astype(float), -dist.T)[0, 1:]
            groups = [dist[correct], dist[~correct]]
            result[model] = (corr, [(len(g), g.mean(0), g.var(0)) for g in groups])
        return result


    def _heatmap():
        corr = np.stack([v[0] for v in _summary().values()])
        extent = max(.2, np.ceil(np.nanmax(np.abs(corr)) * 20) / 20)
        models = [f"DeiT-{m}" for m in MODELS]
        fig = go.Figure(go.Heatmap(
            z=corr.tolist(), x=LAYERS, y=models, xgap=3, ygap=3, zmin=-extent, zmax=extent,
            colorscale=[[0, "#BE5C29"], [.33, "#F7E5D7"], [.5, "#F7F9FA"], [.7, "#ADDCD5"], [1, "#006C66"]],
            showscale=False, hovertemplate="%{y} · Layer %{x}<br>r = %{z:.4f}<extra></extra>"))
        for name, row in zip(models, corr):
            for layer, r in zip(LAYERS, row):
                fig.add_annotation(x=layer, y=name, text=f"{r:.3f}", showarrow=False,
                                   font=dict(color="white" if abs(r) > .75 * extent else INK, size=13))
        fig.update_layout(height=197, margin=dict(t=32, b=4, l=92, r=4), template="plotly_white",
                          font=dict(color=INK, family=FONT), dragmode=False)
        fig.update_xaxes(side="top", tickmode="array", tickvals=LAYERS, fixedrange=True, showgrid=False)
        fig.update_yaxes(autorange="reversed", fixedrange=True, showgrid=False, ticksuffix="  ")
        return fig


    def _lines(model, groups):
        fig = make_subplots(rows=2, cols=1, vertical_spacing=.19)
        for row, ytitle in [(1, "Mean distance (px)"), (2, "Variance (px²)")]:
            biggest = max(np.max(g[row]) for _, gs in _summary().values() for g in gs)
            for k, g in enumerate(groups):
                label = ("Correct", "Incorrect")[k]
                fig.add_trace(go.Scatter(
                    x=LAYERS, y=g[row].tolist(), name=label, mode="lines+markers",
                    line=dict(color=(POSITIVE, NEGATIVE)[k], dash=("solid", "dash")[k], width=2.3),
                    marker=dict(size=7, symbol=("circle", "square")[k]), legendgroup=label,
                    showlegend=(row == 1), hovertemplate=label+" · L%{x}<br>%{y:.2f} "+
                    ("px" if row == 1 else "px²")+"<extra></extra>"), row=row, col=1)
            fig.update_yaxes(title_text=ytitle, title_font_size=12, title_standoff=6,
                             range=[0, np.ceil(biggest * 1.05 / 10) * 10], gridcolor=GRID, row=row, col=1)
        fig.update_xaxes(tickmode="array", tickvals=LAYERS, range=[.65, 12.35], showgrid=False)
        fig.update_xaxes(title_text="Transformer layer", title_font_size=12, row=2, col=1)
        fig.update_layout(height=440, autosize=True, template="plotly_white",
                          margin=dict(t=42, b=49, l=62, r=13),
                          font=dict(family=FONT, color=INK, size=12),
                          legend=dict(orientation="h", x=.5, xanchor="center", y=1.02, yanchor="bottom"),
                          hovermode="x unified")
        return dcc.Graph(figure=fig, className="attn-lines",
                         config={**CFG, "toImageButtonOptions": {
                             **CFG["toImageButtonOptions"], "filename": f"attention_{model}"}},
                         style={"width": "100%", "height": "440px", "minHeight": "440px", "minWidth": 0})


    def _comparison():
        panels = []
        for model, (_, groups) in _summary().items():
            panels.append(html.Div([
                html.Strong(f"DeiT-{model}"),
                html.Div(f"{groups[0][0]} correct  ·  {groups[1][0]} incorrect", className="muted"),
                _lines(model, groups)
            ], style={"minWidth": 0, "textAlign": "center"}))
        return fold_panel("attn-comparison", "Attention proximity and prediction correctness", [
            html.Div(
                dcc.Graph(figure=_heatmap(), config=CFG, id="attn-correlation",
                          style={"minWidth": "805px", "height": "197px"}),
                style={"overflowX": "auto"}),
            html.Div(panels, className="attn-models")
        ])


    def layout():
        mode = dcc.RadioItems(id="attn-mode", className="seg", inline=True, value="cls",
                              options=[{"label": "CLS attention", "value": "cls"},
                                       {"label": "Gaussian density", "value": "density"}])
        return html.Div([
            _comparison(),
            fold_panel("attn-images", "Attention across transformer layers", [
                html.Div(id="attn-meta", className="muted", style={"margin": "9px 0 12px"}),
                html.Div(id="attn-key", style={"fontSize": "13px"}),
                html.Div(id="attn-grid", className="grid12"),
            ], mode),
        ], className="attention-view")


    def register(app):
        @app.callback(Output("attn-grid", "children"), Output("attn-meta", "children"),
                      Output("attn-key", "children"), Input("model", "value"),
                      Input("image-id", "value"), Input("attn-mode", "value"))
        def render(model, image_id, mode):
            model = model.split("-")[-1].capitalize()
            i = int(image_id or 0)
            r = _load(model)
            meta = (f"DeiT-{model}  ·  Dataset label {GESTURES[r['truth'][i]]}  ·  "
                    f"Prediction {GESTURES[r['pred'][i]]} ({r['confidence'][i]:.1%})")
            key = []
            if mode == "density":
                key = [html.B("×", style={"color": "#D02242"}), " Attention center"]
                if np.isfinite(r["dist"][i]).all():
                    key += ["   ·   ", html.B("□", style={"color": "#0085AD"}), " Gesture box   ·   ",
                            html.B("+", style={"color": "#078044"}), " Box center   ·   – – Distance"]
                else:
                    key += ["   ·   No matching gesture box"]
            return _cards(model, i, mode), meta, key

    return layout, register


# 5. Dashboard styles
# --------------------------------------------------------------------------

STYLE = r"""
*{box-sizing:border-box}
:root{
  --ink:#302e2a; --muted:#69655e; --accent:#a44528; --tint:#f8eae2;
  --paper:#f8f7f3; --panel:#fcfbf8; --rule:#e1ded6; --stroke:#cdc9c0; --wash:#eeece6;
  --serif:Georgia,"Times New Roman",serif;
  --gutter:clamp(20px,4vw,70px); --gap:20px; --inset:24px;
}
body{
  margin:0; color:var(--ink); background:var(--paper);
  font:15px/1.45 "Segoe UI","Helvetica Neue",Arial,sans-serif;
  font-variant-numeric:tabular-nums;
  --Dash-Stroke-Strong:var(--stroke); --Dash-Fill-Interactive-Strong:var(--accent);
  --Dash-Fill-Interactive-Weak:var(--tint); --Dash-Text-Strong:var(--ink);
  --Dash-Text-Weak:var(--muted); --Dash-Fill-Inverse-Strong:#fff;
}
button,input{font:inherit}
button,summary{cursor:pointer}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,h4{color:var(--ink);margin:0 0 10px;line-height:1.2}
h1,h2,h3{font-family:var(--serif);font-weight:400;letter-spacing:-.025em}
h1{font-size:clamp(26px,2.4vw,34px);margin:0}
h2{font-size:26px}
h3{font-size:22px}
h4{font-size:16px;font-weight:600}
p{margin:7px 0 14px}
.muted,footer{font-size:13px;color:var(--muted)}
.frame{width:min(1280px,calc(100% - 2 * var(--gutter)));margin-inline:auto}
main.frame{padding-bottom:var(--gap)}
.header-in,.page-title,.dataset,.split,footer,.navbar,.sidebar-bottom{
  display:flex;align-items:center;justify-content:space-between;
}
.header-in{min-height:80px;gap:12px}
.page-title{gap:16px}
.model-family{padding-left:16px;border-left:1px solid var(--stroke);color:var(--muted);font-size:16px}
.dataset{font-size:14px;color:var(--muted);gap:16px}
.dataset b{font-weight:600;color:var(--ink)}
.dataset span{border-left:1px solid var(--stroke);padding-left:16px;line-height:1.1}
.overview,.card{border:1px solid var(--rule);background:white;border-radius:12px;min-width:0}
.overview{display:grid;grid-template-columns:clamp(262px,22%,282px) minmax(0,1fr)}
.diagram-wrap{display:flex;align-items:center;min-width:0;overflow:auto;border-radius:inherit}
.diagram{width:100%;height:auto;display:block;aspect-ratio:1600/880}
.sidebar{
  display:flex;flex-direction:column;justify-content:space-between;min-width:0;gap:14px;
  padding:20px 21px;background:var(--panel);border-right:1px solid var(--rule);border-radius:12px 0 0 12px;
}
.sidebar>div>label,.nr-label,.pred .split{
  display:block;color:var(--muted);font-size:13px;font-weight:600;margin:0 0 6px;
}
.sidebar .seg{width:100%}

/* Radio groups share the same selection and keyboard focus states. */
.seg,.nr-switch,.nav-choices{display:flex;align-items:center}
.seg,.nr-switch{gap:2px;padding:3px;background:var(--wash);border-radius:8px;max-width:100%;width:fit-content}
.seg label,.nr-switch label,.nav-choices label{
  cursor:pointer;position:relative;text-align:center;white-space:nowrap;display:block!important;
  font-weight:600;line-height:1.45;color:var(--muted);transition:background .15s,color .15s;
}
.seg label,.nr-switch label{flex:1;padding:6px 12px;font-size:13px;border-radius:6px;margin:0}
:is(.seg,.nr-switch) label:not(:has(input:checked)):hover{background:#ffffffb3;color:var(--ink)}
/* Dash 4 wraps radio text in spans and applies its own selected/hover color. */
:is(.seg,.nr-switch) label:has(input:checked){
  background:var(--accent)!important;transition:none;
}
:is(.seg,.nr-switch) label:has(input:checked),
:is(.seg,.nr-switch) label:has(input:checked) span{
  color:#fff!important;-webkit-text-fill-color:#fff;transition:none;
}
.seg input,.nav-choices input,.nr-switch input{position:absolute;width:1px;height:1px;opacity:0}
label:has(input:focus-visible),button:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.stepper{display:grid;align-items:center;grid-template-columns:32px minmax(0,1fr) 32px;gap:5px;font-size:14px}
.stepper :is(#prev,#next),.nr-reset{
  border:1px solid var(--stroke);border-radius:7px;color:var(--ink);background:white;height:37px;
}
.stepper :is(#prev,#next){font:22px/1 Arial,sans-serif;padding:0 0 3px}
.nr-reset{font-size:13px;font-weight:600;padding:6px 13px}
.stepper :is(#prev,#next):hover,.nr-reset:hover{background:var(--tint);border-color:var(--accent);color:var(--accent)}
#image-id{position:relative;z-index:25;min-width:0}
#image-id .dash-dropdown-trigger{padding-inline:8px;grid-template-columns:minmax(0,1fr) auto}
#nr-gesture{font-size:14px}
body .dash-dropdown,.Select-control{border-color:var(--stroke);border-radius:7px;min-height:37px}
body .Select.is-focused>.Select-control{border-color:var(--accent);box-shadow:none}
body .VirtualizedSelectFocusedOption{background:var(--tint)}
.pred,.sidebar-bottom{border-top:1px solid var(--rule);padding-top:12px}
.pred .split{display:flex;gap:5px}
.pred .split span{color:var(--ink);font-weight:500}
.guess{
  display:grid;align-items:center;grid-template-columns:1fr 1.14fr 1fr 14px;gap:5px;
  font-size:13px;padding:7px;border-radius:5px;
}
.guess span:nth-child(3),.guess strong{text-align:right}
.guess strong{font-size:15px;line-height:1}
.guess.active{background:var(--tint)}
.guess.active span:first-child{color:var(--accent);font-weight:600}
.ok{color:#286e63}.miss{color:#ac4533}
.sidebar-bottom{font-size:14px;color:var(--muted)}
.sidebar-bottom b{font-size:22px;line-height:1.2;letter-spacing:-.03em;color:var(--ink);font-weight:600}

.navbar{
  position:sticky;top:0;z-index:20;background:var(--paper);margin:4px 0 var(--gap);
  border-bottom:1px solid var(--stroke);
}
.nav-choices{flex-wrap:wrap;gap:0 clamp(14px,1.8vw,28px);min-width:0}
.navbar a{white-space:nowrap;margin-left:12px}
.amin-figure{display:block;width:100%;height:auto}
.amin-controls{display:flex;align-items:center;gap:10px;max-width:100%;flex-wrap:wrap}
.amin-charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;padding-top:8px}
.amin-charts>div{min-width:0}
.amin-charts h4{text-align:center;font-size:15px;margin:0}
.amin-chart{height:350px;min-height:320px;width:100%;min-width:0}
.amin-example{width:180px;max-width:100%;font-size:14px}
.amin-count{padding:5px 10px;border-radius:6px;background:var(--tint);color:var(--accent);font-size:13px;font-weight:600}
.amin-figure-link{display:block;cursor:zoom-in}
.amin-figure-link:hover{outline:1px solid var(--rule)}
.amin-view{display:grid;gap:var(--gap);grid-template-columns:minmax(0,1fr)}
.nav-choices label{padding:16px 0 13px;border-bottom:2px solid transparent;margin-bottom:-1px}
.nav-choices label:hover{color:var(--ink)}
.nav-choices label:has(input:checked){border-bottom-color:var(--accent);color:var(--accent)}
.navbar a{color:var(--muted);font-size:13px;font-weight:500}
.navbar a:hover{color:var(--accent)}
#content,.gradient-view,.attention-view{min-width:0}
.gradient-view,.attention-view{display:grid;grid-template-columns:minmax(0,1fr);gap:var(--gap)}
.card{padding:var(--inset);margin:0}
.split{gap:12px;flex-wrap:wrap}
.split h2,.split h3{margin:0}
footer{padding:var(--gap) 0 0;gap:12px;flex-wrap:wrap}

/* Neuron comparison */
.nr-controls,.nr-heading,.nr-sub,.nr-key{display:flex;align-items:center}
.nr-controls{flex-wrap:wrap;gap:14px var(--inset);padding:8px 0 var(--gap)}
.nr-sub,.nr-heading{justify-content:space-between;flex-wrap:wrap;gap:6px 12px}
.nr-sub{font-size:13px;line-height:1.5;color:var(--muted);border-top:1px solid var(--rule);padding-top:14px}
.nr-key{gap:8px;white-space:nowrap;font-size:12px;color:var(--muted)}
.nr-scale,.nr-viridis{width:154px;height:10px;background:linear-gradient(90deg,#103967,#266aaa,#74adcf,#c0dbec,#f9f9f6,#f8ccb6,#ed8976,#c33946,#811130)}
.nr-viridis{background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725);width:60%}
.nr-vkey{justify-content:center;gap:10px;margin:6px 0 0 45px}
.nr-chart{min-width:510px}.nr-wide{min-width:930px}
.nr-scroll{overflow-x:auto;min-width:0;max-width:100%}
.nr-graph{max-width:100%;min-width:0}
.nr-side h4{margin-bottom:4px}
.nr-bottom{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:var(--inset);align-items:start}
.nr-side{min-width:0}

/* Gradient and attention views */
.gr-overview{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,.8fr);gap:var(--gap)}
.gr-overview:has(>.gr-image[hidden]){grid-template-columns:minmax(0,1fr)}
.gr-outcome{display:flex;flex-direction:column}
.gr-outcome h3{margin-bottom:14px}
#gr-view{width:100%;margin-bottom:6px}
#gr-view label{display:flex!important;align-items:center;justify-content:center;white-space:normal;padding-inline:8px}
.gr-peak-note{border-top:1px solid var(--rule);padding-top:10px;margin-top:8px}
.gr-plot{position:relative;min-width:0;min-height:360px;flex:1}
#gr-bars{position:absolute;inset:0;width:100%;height:100%}
#gr-sample img{aspect-ratio:1;object-fit:contain}
.attn-models{
  display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:var(--gap);
  margin-top:var(--gap);padding-top:var(--gap);border-top:1px solid var(--rule);
}
.attn-models>div{min-width:0}
.attn-models .muted{margin:2px 0 4px}
.attn-lines{height:440px;min-height:440px;width:100%}
#attn-key:not(:empty){margin-bottom:14px}
.grid12{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:var(--gap) 16px;text-align:center}
.grid12 img{display:block;width:100%;height:auto;border-radius:6px;margin:6px 0}
.grid12>*{min-width:0;margin:0}

/* Each heading controls one complete analysis row. */
.fold-heading{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.fold-heading h2{flex:1 1 auto;min-width:0;margin:0}
.fold-button{
  display:flex;align-items:center;width:100%;gap:12px;color:inherit;text-align:left;
  background:none;border:0;padding:4px 0;font:inherit;letter-spacing:inherit;border-radius:4px;
}
.fold-button::before{
  content:"";width:8px;height:8px;flex:none;margin:0 4px 3px 3px;
  border:solid var(--accent);border-width:0 2px 2px 0;transform:rotate(45deg);
}
.fold-button[aria-expanded="false"]::before{transform:rotate(-45deg);margin-bottom:0}
.fold-button:hover{color:var(--accent)}
.fold-heading:has(.fold-button[aria-expanded="false"])>:not(h2),
.fold-heading:has(.fold-button[aria-expanded="false"])+.fold-body{display:none}
.fold-heading:has(.fold-button[aria-expanded="true"]),.architecture>.fold-heading{margin-bottom:12px}
.fold-panel:has(.fold-button[aria-expanded="false"]){padding-block:12px}
.fold-row>.fold-heading h2,.architecture>.fold-heading h2{font-size:22px}
.fold-row>.fold-heading:has(.fold-button[aria-expanded="false"]){padding-bottom:10px;border-bottom:1px solid var(--rule)}
.neurons{display:grid;grid-template-columns:minmax(0,1fr);gap:var(--gap)}
.nr-heading{padding:0 0 16px;margin:0;border:0}
.nr-heading h3{margin:0;font:600 15px/1.45 "Segoe UI",Arial,sans-serif;letter-spacing:0}

/* Keep model and layer visible. The hidden image picker retains its selection. */
.architecture:has(.fold-button[aria-expanded="false"]) .overview{display:block}
.architecture:has(.fold-button[aria-expanded="false"]) :is(.diagram-wrap,#image-picker,.pred,.sidebar-bottom){display:none}
.architecture:has(.fold-button[aria-expanded="false"]) .sidebar{
  display:grid;border:0;border-radius:inherit;padding-block:12px;align-items:end;
  grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--gap);
}

@media(max-width:1240px){
  :root{--gutter:3vw;--gap:16px;--inset:20px}
  .sidebar{padding:16px;gap:10px}
  .header-in{min-height:70px}
}
@media(max-width:1150px){
  :root{--gutter:24px;--inset:18px}
  .overview{grid-template-columns:248px minmax(0,1fr)}
  .grid12{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(max-width:980px){
  .amin-charts{grid-template-columns:minmax(0,1fr);gap:24px}
  .amin-chart{height:320px}
  :root{--inset:16px;--gutter:18px}
  .attn-models,.nr-bottom,.gr-overview{grid-template-columns:minmax(0,1fr)}
  .gr-image h3,#gr-sample{max-width:430px;margin-inline:auto}
  .gr-plot{min-height:clamp(365px,55vw,480px)}
  .overview{display:flex;flex-direction:column}
  .sidebar{
    display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;
    border-radius:12px 12px 0 0;border-right:0;border-bottom:1px solid var(--rule);
  }
  .pred{display:flex;grid-column:1/-1;gap:6px;justify-content:space-between;padding-top:8px;align-items:center}
  .sidebar-bottom{grid-column:1/-1;padding-top:8px}
  .sidebar-bottom b{font-size:17px}
  .guess{display:flex;gap:6px;flex-wrap:wrap}
  .pred .split{margin:0}
  .navbar a{display:none}
  .seg label{padding:6px 8px}
  .nr-controls{gap:12px}
}
@media(max-width:720px){
  :root{--gutter:12px;--gap:12px;--inset:14px}
  .header-in{min-height:60px}
  .dataset span,.model-family{display:none}
  .sidebar{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;padding:12px}
  #image-picker{grid-column:1/-1;grid-row:2}
  .pred{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px}
  .pred .split{grid-column:1/-1}
  .guess{display:grid;grid-template-columns:1fr auto;gap:4px;font-size:12px;padding:5px}
  .guess span:nth-child(3){text-align:left}
  .nav-choices{justify-content:flex-start;gap:0 14px;width:100%;padding-block:3px}
  .nav-choices label{padding:7px 0 5px;font-size:clamp(11px,3.2vw,13px)}
  .grid12{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 8px}
  .diagram{min-width:710px}
  .seg{flex-wrap:wrap}
  .seg label{font-size:12px;padding:6px 4px}
  .sidebar>div>label{font-size:12px}
  h2{font-size:22px}h3{font-size:20px}
}
@media(max-width:500px){
  #gr-view{display:grid;grid-template-columns:1fr 1.15fr .8fr;width:100%}
  #gr-view label{padding:6px 3px;line-height:1.3}
  .gr-plot{overflow-x:auto}
  #gr-bars{min-width:450px}
  .nr-side{overflow-x:auto}.nr-side .nr-graph{min-width:415px}.nr-scale{width:100px}
  .nr-switch label{padding-inline:9px}
}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""


# 6. Application, model selection, training history and callbacks
# --------------------------------------------------------------------------

SIZES = ["Tiny", "Small", "Base"]
GESTURES = ["Call", "Dislike", "Fist", "Four", "Like"]
PALETTE = ["#46658D", ACCENT, POSITIVE]
TABS = [("Training", "training"), ("Attention", "attention"),
        ("Neuron patterns", "neurons")]

results = {}
for size in SIZES:
    with np.load(ROOT/f"attn_{size.lower()}.npz") as f:
        results[size] = {k:f[k] for k in ("pred","truth","confidence")}
        results[size]["has_box"] = np.isfinite(f["bbox"]).all(axis=1)
truth = results["Tiny"]["truth"]
N = len(truth)
with (ROOT / "training.csv").open(newline="",encoding="utf-8-sig") as file:
    history = list(csv.DictReader(file))

app = Dash(__name__,title="Gesture Explorer · DeiT",update_title=None,
           suppress_callback_exceptions=True,assets_folder=str(ROOT/"assets"))
server = app.server
app.index_string = (app.index_string
                    .replace("{%favicon%}", '<link rel="icon" href="data:,">')
                    .replace("</head>", "<style>" + STYLE + "</style></head>"))

neurons_layout, register_neurons = build_neurons()
attention_layout, register_attention = build_attn_view()


def switch(key, choices, value):
    return dcc.RadioItems(id=key,value=value,inline=True,className="seg",
                          options=[{"label":name,"value":v} for name,v in choices])


def fold_heading(key, title, controls=None):
    targets = "panel-" + key
    if key == "architecture":
        targets += " image-picker prediction summary"
    button = html.Button(
        title, type="button", className="fold-button", n_clicks=0,
        id={"type": "fold", "panel": key},
        **{"aria-expanded": "true", "aria-controls": targets},
    )
    return html.Div([html.H2(button), controls], className="fold-heading")


def fold_panel(key, title, body, controls=None, *, row=False):
    return html.Section([
        fold_heading(key, title, controls),
        html.Div(body, className="fold-body", id="panel-" + key),
    ], className="fold-row" if row else "card fold-panel", id=key, key=key)


def model_controls():
    return html.Aside([
        html.Div([html.Label("DeiT model"),switch("model",[(m,m) for m in SIZES],"Tiny")]),
        html.Div([html.Label("Test image",htmlFor="image-id"),
                  html.Div([html.Button("‹",id="prev",title="Previous image",**{"aria-label":"Previous image"}),
                    dcc.Dropdown(id="image-id",value=N-1,clearable=False,
                        options=[{"label":f"#{i:03d}  ·  {GESTURES[t]}","value":i} for i,t in enumerate(truth)]),
                    html.Button("›",id="next",title="Next image",**{"aria-label":"Next image"})],className="stepper")],
                 id="image-picker"),
        html.Div([html.Label("W₂ projection · Layer"),
                  switch("focus-layer", [(f"L{layer}", layer) for layer in ANALYZED_LAYERS], ANALYZED_LAYERS[-1])]),
        html.Div(id="prediction",className="pred"),
        html.Div(id="summary",className="sidebar-bottom")
    ],className="sidebar")

def training():
    metric = switch("metric", [("Training", "best_train_acc"), ("Best validation", "best_val_acc")],
                    "best_train_acc")
    return fold_panel("training", "Accuracy across training epochs",
                      dcc.Graph(id="learning", config={"displaylogo": False, "toImageButtonOptions": {"scale": 3}}),
                      metric)


amin_views = register_views(app, ROOT.parent, fold_panel, switch, SIZES, PALETTE,
                            results["Tiny"]["has_box"])
TABS.extend((label, key) for key, (label, _) in amin_views.items())


app.layout = html.Div([
    html.Header([html.Div([
        html.Div([html.H1("Gesture Explorer"), html.Span("DeiT", className="model-family")],
                 className="page-title"),
        html.Div([html.B("HaGRID"),html.Span(f"{N} test images"),html.Span("5 gestures")],className="dataset")
    ],className="frame header-in")]),
    html.Main([
        html.Section([
            fold_heading("architecture", "Model architecture"),
            html.Div([
                model_controls(),
                html.Div(html.Img(id="diagram", className="diagram",
                         alt="DeiT architecture with W₂ projections highlighted in blocks 1, 6 and 12"),
                         className="diagram-wrap", id="panel-architecture"),
            ], className="overview"),
        ], className="architecture"),
        html.Nav([
            dcc.RadioItems(id="section",value=TABS[0][1],inline=True,className="nav-choices",
                options=[{"label":label,"value":value} for label,value in TABS]),
            html.A(id="current",href="#top",title="Go to model selection")
        ],className="navbar"),
        html.Div(id="content"),
        html.Footer(["DeiT · 16 × 16 px patches · 224 × 224 px input",html.A("Back to model ↑",href="#top")])
    ],className="frame")
],id="top")

# Keep the mounted inputs and plots intact when a section is folded.
app.clientside_callback(
    """
    function(clicks) {
        const expanded = clicks % 2 === 0;
        if (expanded) {
            requestAnimationFrame(() => requestAnimationFrame(() => window.dispatchEvent(new Event('resize'))));
        }
        return String(expanded);
    }
    """,
    Output({"type": "fold", "panel": MATCH}, "aria-expanded"),
    Input({"type": "fold", "panel": MATCH}, "n_clicks"),
    prevent_initial_call=True,
)

@app.callback(Output("image-id","value"),Input("prev","n_clicks"),Input("next","n_clicks"),
              State("image-id","value"),prevent_initial_call=True)
def step(prev,nxt,image_id):
    return (image_id + (1 if ctx.triggered_id=="next" else -1)) % N

@app.callback(Output("diagram","src"),Output("prediction","children"),
              Output("summary","children"),
              Input("model","value"),Input("image-id","value"),Input("focus-layer","value"))
def select(model,i,layer):
    d = results[model]
    prediction = GESTURES[d["pred"][i]]
    diagram = architecture_svg(model, i, prediction, d["confidence"][i], layer)
    rows = []
    for name in SIZES:
        r = results[name]
        correct = r["pred"][i] == truth[i]
        rows.append(html.Div([html.Span(name),html.B(GESTURES[r["pred"][i]]),
            html.Span(f'{r["confidence"][i]:.1%}'),html.Strong("✓" if correct else "×",
                title="Correct" if correct else "Incorrect",className="ok" if correct else "miss")],
            className="guess active" if name==model else "guess"))
    acc = np.mean(d["pred"]==truth)
    info = [html.Div(["Predictions",html.Span(f"Label · {GESTURES[truth[i]]}")],className="split"),*rows]
    if not d["has_box"][i]:
        info.append(html.Span("No matching gesture box", className="muted"))
    summary = [html.Span("Test accuracy"),html.B(f"{acc:.1%}")]
    return diagram, info, summary

@app.callback(Output("current","children"),Input("section","value"),Input("model","value"),
              Input("image-id","value"),Input("focus-layer","value"))
def current_selection(key, model, i, layer):
    # Amin's saved queries and overlays have their own image selectors.
    if key in amin_views:
        return f"DeiT-{model}  ↑"
    return f"DeiT-{model}  ·  L{layer}  ·  #{i:03d}  ↑"

@app.callback(Output("content","children"),Input("section","value"))
def section(key):
    if key in amin_views: return amin_views[key][1]()
    if key=="neurons": return neurons_layout()
    if key=="attention": return attention_layout()
    return training()

@app.callback(Output("learning","figure"),
              Input("metric","value"),Input("model","value"))
def curves(metric,chosen):
    fig = go.Figure()
    for model,color in zip(SIZES,PALETTE):
        y = [float(row[metric]) for row in history if row["model"]==model.lower()]
        x = list(range(1,len(y)+1))
        best = int(np.argmax(y))
        fig.add_scatter(x=x,y=y,name=f"DeiT-{model}  ·  {max(y):.2%}",mode="lines+markers",
            line=dict(color=color,width=3.7 if model==chosen else 2.4),
            marker=dict(size=[15 if i==best else 8 for i in range(len(y))],
                        line=dict(color="white",width=1.5)),
            hovertemplate=f"DeiT-{model} · epoch %{{x}}<br>%{{y:.2%}}<extra></extra>")
        fig.add_hline(y=max(y),line_color=color,line_dash="dash",opacity=.37,line_width=1.4)
    fig.update_layout(template="plotly_white",height=480,margin=dict(l=60,r=22,t=68,b=60),
        font=dict(family=FONT,color=INK,size=14),hovermode="x unified",
        legend=dict(orientation="h",y=1.04,x=0,yanchor="bottom"),
        xaxis=dict(title="Epoch",dtick=1,gridcolor="#F1EFEA"),
        yaxis=dict(title="Accuracy",tickformat=".0%",gridcolor=GRID,
                   range=[.35 if metric=="best_train_acc" else .62,1.02]))
    return fig

register_neurons(app)
register_attention(app)

if __name__=="__main__":
    app.run(host="127.0.0.1",port=int(os.getenv("PORT","8050")),debug=False)
