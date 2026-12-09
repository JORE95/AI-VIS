"""Explore Amin Same's precomputed nearest-neighbor and SHAP results."""

import csv
from pathlib import Path
from statistics import fmean

import plotly.graph_objects as go
from dash import Input, Output, dcc, html, no_update
from flask import abort, send_file


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _comparison(rows, metric, group, sizes, colors):
    """Average over images within each model, excluding missing metadata."""
    fig = go.Figure()
    by_model = {s: [r for r in rows if r["model"] == s.lower()] for s in sizes}

    def bars(name, groups, field, color):
        samples = [[float(r[field]) for r in subset if r[field]] for subset in groups.values()]
        value = "%{y:.2f}×" if group == "enrichment" else "%{y:.1%}"
        fig.add_bar(name=name, x=list(groups), y=[fmean(v) if v else None for v in samples],
                    marker_color=color, customdata=[len(v) for v in samples],
                    hovertemplate="%{x} · " + name + "<br>" + value +
                                  "<br>%{customdata} images<extra></extra>")

    if group == "gesture":
        labels = sorted({r["true_label"] for r in rows})
        for size, color in zip(sizes, colors):
            bars(size, {label.title(): [r for r in by_model[size] if r["true_label"] == label]
                        for label in labels}, metric, color)
    elif group == "metadata":
        errors = {s: [r for r in subset if r["correct"] == "False"]
                  for s, subset in by_model.items()}
        for field, color in zip(("hand", "gender", "race"), colors):
            bars("Same " + field, errors, "wrong_nn_same_" + field, color)
        fig.add_hline(y=.5, line_dash="dash", line_width=1.5, line_color="#69655e",
                      name="Hand baseline (50%)", showlegend=True)
    elif group == "enrichment":
        bars("Enrichment", by_model, "box_enrichment", colors)
        fig.update_traces(showlegend=False)
        fig.add_hline(y=1, line_dash="dash", line_width=1.5, line_color="#69655e",
                      name="Uniform baseline (1×)", showlegend=True)
    else:
        for correct, name, color in (("False", "Misclassified", colors[1]), ("True", "Correct", colors[2])):
            bars(name, {s: [r for r in subset if r["correct"] == correct]
                        for s, subset in by_model.items()}, metric, color)

    fig.update_layout(template="plotly_white", barmode="group",
                      margin=dict(l=46, r=8, t=65, b=44), bargap=.24,
                      legend=dict(orientation="h", x=.5, xanchor="center", y=.97,
                                  yref="container", yanchor="top",
                                  font=dict(size=11), itemwidth=30),
                      font=dict(family="Segoe UI, Arial, sans-serif", color="#302e2a"),
                      yaxis=dict(gridcolor="#e7e3dc", rangemode="tozero"),
                      xaxis=dict(fixedrange=True, type="category", tickangle=-25 if group == "gesture" else 0))
    if group == "enrichment":
        fig.update_yaxes(ticksuffix="×")
    else:
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
    return fig


def register_views(app, root, panel, switch, sizes, colors, has_box):
    # Keep the original four tabs usable in standalone dashboard distributions.
    sources = (root / "Amin Same", root / "Experiments" / "Amin Same", root / "Experiments" / "Amin")
    source = next((p for p in sources if (p / "shap_outputs").is_dir()), None)
    if source is None:
        return {}
    nn = source / "nn_generalization_outputs"
    shap = source / "shap_outputs"
    maps = source / "nn_outputs"
    files = {path.relative_to(source).as_posix(): path
             for folder in (nn, shap, maps) for path in folder.rglob("*.png")}

    @app.server.get("/amin-figures/<path:key>")
    def amin_figure(key):
        # Only the exported figures are public, never the notebook or raw CSVs.
        if key not in files:
            abort(404)
        return send_file(files[key], conditional=True)

    def url(key):
        return app.get_relative_path("/amin-figures/" + key)

    def figure(key, alt):
        if key not in files:
            return html.P("No figure is available for this selection.", className="muted")
        return html.A(html.Img(src=url(key), alt=alt, className="amin-figure"),
                      href=url(key), target="_blank", rel="noopener", className="amin-figure-link",
                      title="Open full-size figure in a new tab")

    views = {}
    queries = [("Call", "call1"), ("Dislike", "dislike1"), ("Fist", "fist2"), ("Like", "like1")]

    def neighbor_layout():
        return panel("nn-map", html.Span("Five nearest training images", id="nn-title"), html.Div(id="nn-output"),
                     switch("nn-query", queries, queries[0][1]))

    @app.callback(Output("nn-output", "children"), Output("nn-title", "children"),
                  Input("model", "value"), Input("nn-query", "value"))
    def neighbor_map(model, query):
        image = figure(f"nn_outputs/{model.lower()}/nn_2d_{query}.png",
                       f"DeiT-{model} embedding map and five nearest neighbors for {query}")
        return image, f"Five nearest training images · DeiT-{model}"

    def comparison(kind, rows, title, metric, charts):
        # Use the same model order and color pairing as the training curves.
        figures = [(group, label, _comparison(rows, metric, group, sizes, colors))
                   for group, label in charts]

        def layout():
            plots = html.Div([
                html.Div([
                    html.H4(label),
                    # Dash 4 gives responsive graphs an inline height of 100%.
                    # Size the parent so the graph has a definite height on first render.
                    html.Div(dcc.Graph(
                        id=f"{kind}-{group}-chart", figure=fig, responsive=True,
                        style={"height": "100%", "width": "100%"},
                        config={"displaylogo": False, "modeBarButtonsToRemove": [
                            "select2d", "lasso2d", "pan2d", "zoom2d"]},
                    ), className="amin-chart")
                ]) for group, label, fig in figures
            ], className="amin-charts")
            return panel(kind + "-comparison", title, plots)
        return layout

    knn_panels = [neighbor_layout] if maps.is_dir() else []
    if (nn / "nn_500_metrics.csv").is_file():
        knn = comparison("knn", _read(nn / "nn_500_metrics.csv"), "k-NN metrics", "knn_true_purity", [
            ("outcome", "Class purity by prediction outcome"),
            ("gesture", "Class purity by gesture"),
            ("metadata", "Metadata matches for wrong neighbors"),
        ])
        knn_panels.append(knn)

    if knn_panels:
        def knn_layout():
            return html.Div([build() for build in knn_panels], className="amin-view")

        views["knn"] = ("k-NN", knn_layout)

    if not (shap / "shap_inside_box_metrics.csv").is_file():
        return views
    shap_rows = _read(shap / "shap_inside_box_metrics.csv")
    test = root / "Data" / "Test_set.csv"
    test_ids = [Path(row["X"]).stem for row in _read(test)] if test.is_file() else []
    if test_ids:
        # Older SHAP exports used the first available box even for another gesture.
        valid = {uid for uid, matched in zip(test_ids, has_box, strict=True) if matched}
        shap_rows = [r for r in shap_rows if r["id"] in valid]
    shap_chart = comparison("shap", shap_rows, "Positive SHAP values inside the hand box",
                            "inside_box_pos_mass", [
        ("outcome", "SHAP mass by prediction outcome"),
        ("gesture", "SHAP mass by gesture"),
        ("enrichment", "Hand box enrichment"),
    ])
    # The export uses image UUIDs. Match them to the dashboard's test order.
    labels = {r["id"]: r["true_label"] for r in shap_rows}
    examples = {i: uid for i, uid in enumerate(test_ids)
                if uid in labels and all(f"shap_outputs/{s.lower()}/shap_{uid}.png" in files for s in sizes)}

    @app.callback(Output("shap-example", "value"), Input("image-id", "value"))
    def follow_test_image(index):
        return index if index in examples else no_update

    @app.callback(Output("shap-output", "children"), Output("shap-title", "children"),
                  Input("model", "value"), Input("shap-example", "value"))
    def overlay(model, index):
        image = figure(f"shap_outputs/{model.lower()}/shap_{examples[index]}.png",
                       f"DeiT-{model} hand box and positive SHAP attribution for test image {index}")
        return image, f"SHAP image comparison · DeiT-{model}"

    def shap_layout():
        sections = []
        if examples:
            selector = dcc.Dropdown(
                id="shap-example", className="amin-example", clearable=False,
                options=[{"label": f"#{i:03d} · {labels[uid].title()}", "value": i}
                         for i, uid in examples.items()], value=next(iter(examples)))
            controls = html.Div([
                html.Span(f"{len(examples)} images", className="amin-count"), selector,
            ], className="amin-controls")
            sections.append(panel("shap-overlay", html.Span("SHAP image comparison", id="shap-title"),
                                  html.Div(id="shap-output"), controls))
        sections.append(shap_chart())
        sections.append(panel("shap-hands", "Hand heatmaps by gesture", [
            figure("shap_outputs/shap_canonical_hand_heatmaps.png",
                   "Average positive SHAP values inside hand boxes for each model and gesture")
        ]))
        return html.Div(sections, className="amin-view")

    views["shap"] = ("SHAP", shap_layout)
    return views
