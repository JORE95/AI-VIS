"""Compare post-GELU patch activations across three ViT models.

Usage: python plot.py [path/to/Neuron_Visualizations] [-o ViT_Comparison.png]
Dependencies: numpy and matplotlib. Reads <size>_layer_activations.npz files.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MODELS = ('Tiny', 'Small', 'Base')
LAYERS = (1, 6, 12)
GESTURES = ('Call', 'Dislike', 'Fist', 'Four', 'Like')
K = 15
WIDTH, HEIGHT = 1920, 1080
INK, MUTED, TEAL, RULE = '#102D43', '#496175', '#006F72', '#CEDCE4'
CMAP = LinearSegmentedColormap.from_list('act', [
    '#103967','#266AAA','#74ADCF','#C0DBEC','#F9F9F6',
    '#F8CCB6','#ED8976','#C33946','#811130'
], N=1024)


def summarize(values, labels):
    """Match the notebook. Rank by raw differences, display standardized means."""
    means = np.stack([values[labels == k].mean(0) for k in range(len(GESTURES))])
    preferred = means.argmax(axis=0)
    score = (means - means.mean(axis=0)) * len(GESTURES) / (len(GESTURES)-1)
    z = (means - values.mean(0)) / (values.std(0) + 1e-8)
    groups = []
    for k in range(len(GESTURES)):
        candidates = np.flatnonzero(preferred == k)
        if len(candidates) < K:
            raise ValueError(f'Fewer than {K} neurons prefer {GESTURES[k]}.')
        order = np.argsort(score[k, candidates])[::-1]
        groups.append(z[:, candidates[order[:K]]])
    return groups, float(z.max(0).mean())


def load_data(folder):
    split, models = None, {}
    for model in MODELS:
        with np.load(folder / f'{model.lower()}_layer_activations.npz') as data:
            y, p = data['y_true'], data['y_pred']
            if split is None:
                split = y.copy()
            if not np.array_equal(split, y) or y.shape != p.shape:
                raise ValueError('The model files have different test splits.')
            if not np.array_equal(np.unique(y), np.arange(len(GESTURES))):
                raise ValueError('Expected the HaGRID class IDs 0 through 4.')
            panels = {}
            n = data['layer_1'].shape[1]
            for layer in LAYERS:
                x = data[f'layer_{layer}']
                if x.shape != (len(y), n) or not np.isfinite(x).all():
                    raise ValueError(f'Unexpected activation matrix for {model}, layer {layer}.')
                panels[layer] = summarize(x, y)
            models[model] = (n, float(np.mean(p == y)), panels)
    return models, len(split)


def plot(folder, outfile):
    models, samples = load_data(folder)
    plt.rcParams.update({'font.family':'sans-serif',
                         'font.sans-serif':['Arial','DejaVu Sans'],
                         'axes.unicode_minus':True})
    fig = plt.figure(figsize=(16,9), dpi=120, facecolor='white')
    def label(x,y,s,px=22,style='normal',color=INK,align='left'):
        return fig.text(x/WIDTH,1-y/HEIGHT,s,fontsize=px*.6,ha=align,va='center',
                        color=color,weight=style)
    def line(x1,y1,x2,y2,c=RULE,w=1.5):
        fig.add_artist(plt.Line2D([x1/WIDTH,x2/WIDTH],[1-y1/HEIGHT,1-y2/HEIGHT],
                       transform=fig.transFigure, lw=w*.6,color=c,solid_capstyle='butt'))
    def matrix(x, y, w, h, arr):
        a = fig.add_axes([x/WIDTH, 1-(y+h)/HEIGHT, w/WIDTH, h/HEIGHT])
        a.imshow(arr, cmap=CMAP, vmin=-2, vmax=2, interpolation='nearest', aspect='auto')
        a.set_axis_off()

    margin, right = 54, WIDTH-54
    label(margin, 57, 'How ViT neurons respond to hand gestures', 51, 'bold')
    all_last = all(max(row[2], key=lambda l:row[2][l][1])==12 for row in models.values())
    lead = ('All three models show their strongest gesture preferences in layer 12.'
            if all_last else 'Gesture preferences vary by model and layer.')
    label(margin, 111, lead, 29, 'normal', MUTED)
    scale_x = 1404
    label(scale_x, 39, 'Mean activation (z-score)', 21, 'bold')
    matrix(scale_x, 65, right-scale_x, 18, np.linspace(-2,2,512)[None,:])
    for i, t in enumerate(['−2','−1','0','+1','+2']):
        label(scale_x+(right-scale_x)*i/4, 106, t, 19, 'normal', MUTED,
              'left' if i == 0 else 'right' if i == 4 else 'center')
    line(margin, 151, right, 151)

    x0, gap, inner = 311, 35, 5
    pw = (right-x0-2*gap) / 3
    gw = (pw-inner*4)/5
    xs = [x0+i*(pw+gap) for i in range(3)]
    label(margin,222,'Model',22,'bold')
    label(x0-17,222,'True gesture',20,'bold',INK,'right')
    for layer,x in zip(LAYERS, xs):
        label(x+pw/2, 183, f'Layer {layer}',29,'bold',INK,'center')
        for j,gesture in enumerate(GESTURES):
            label(x+j*(gw+inner)+gw/2,222,gesture,20,'bold',MUTED,'center')
    for r,model in enumerate(MODELS):
        n, acc, panels = models[model]
        top, h = 246+r*238, 166
        label(margin,top+43,model,36,'bold')
        label(margin,top+85,f'{n:,} neurons',20,'normal',MUTED)
        label(margin,top+115,f'{acc:.1%} correct',20,'normal',MUTED)
        for j,gesture in enumerate(GESTURES):
            label(x0-17,top+(j+.5)*h/5,gesture,21,'normal',INK,'right')
        for layer,x in zip(LAYERS,xs):
            groups, peak = panels[layer]
            for j,group in enumerate(groups):
                matrix(x+j*(gw+inner),top,gw,h,group)
            label(x,top+h+25,'Mean peak z-score',19,'normal',MUTED)
            xmin, xmax = x+188, x+pw-65
            line(xmin,top+h+25,xmax,top+h+25,'#DBE8EA',7)
            line(xmin,top+h+25,xmin+(xmax-xmin)*peak,top+h+25,TEAL,7)
            label(x+pw,top+h+25,f'{peak:.2f}',24,'bold',TEAL,'right')
        if r < 2:
            line(margin, top+218, right, top+218, '#DFE7EC')
        print(model, n, acc, [round(panels[l][1],5) for l in LAYERS])
    line(margin,950,right,950)
    label(margin,987,f'Each group shows the {K} most selective neurons for that gesture, ranked separately for every model and layer.',22,'normal',INK)
    label(margin,1026,f'We averaged each neuron’s highest class z-score across the full layer. All three models used the same {samples} HaGRID test images.',21,'normal',MUTED)
    fig.savefig(outfile, dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    parser.add_argument('-o','--output',type=Path, default=None)
    args = parser.parse_args()
    plot(args.folder, args.output or args.folder/'ViT_Comparison.png')

