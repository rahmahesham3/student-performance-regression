"""Student performance: what predicts an exam score? A standalone Streamlit app."""

import streamlit as st

from theme import inject_css

st.set_page_config(
    page_title="Student Performance Regression · Rahma Hesham",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()

with st.sidebar:
    st.markdown(
        """
<div style="padding:6px 2px 14px">
  <div style="font-weight:800;font-size:19px;color:#0F172A">Rahma Hesham</div>
  <div style="font-size:12.5px;color:#64748B;margin-top:2px">CS &amp; AI · Minia National University</div>
  <div style="height:1px;background:#E9ECF5;margin:14px 0"></div>
  <div style="font-size:12px;color:#94A3B8;line-height:1.7">
  Three regressions on the student performance dataset.<br>
  Machine learning coursework, visualised.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("[Notebook & code](https://github.com/rahmahesham3/student-performance-regression)")

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme
from theme import REG_COLORS, kpi, section, style_fig, takeaway
from modeling import students_results

res = students_results()
names = res["names"]
df = res["plot_df"]
target = "Exam_Score"

theme.hero(
    "Student Performance Regression",
    "Student Performance Factors · simple, multiple and polynomial regression on 6,606 students.",
    [
        f"{res['rows']:,} students after cleaning",
        f"R² = {res['multiple']['r2']:.3f} with multiple linear regression",
        f"Average error of {res['multiple']['mae']:.2f} score points",
    ],
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi(f"{res['rows']:,}", "Students after cleaning", f"{res['features']} features", theme.SKY)
with c2:
    kpi(f"{res['multiple']['r2']:.3f}", "Best R²", "Multiple Linear", theme.INDIGO)
with c3:
    kpi(f"{res['multiple']['mae']:.2f}", "Mean absolute error", "MAE · score points", theme.AMBER)
with c4:
    kpi(f"{res['poly_features']}", "Polynomial features", "degree 2 expansion", theme.VIOLET)

# ----------------------------------------------------------- correlation
st.write("")
section("Which features move with the score?", "Correlation with Exam_Score")

corr = pd.Series(res["correlations"]).sort_values()
fig = go.Figure(
    go.Bar(
        x=corr.values,
        y=corr.index,
        orientation="h",
        marker=dict(
            color=[theme.MINT if v > 0 else theme.ROSE for v in corr.values],
            line=dict(width=0),
        ),
        text=[f"{v:.2f}" for v in corr.values],
        textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
)
fig.add_vline(x=0, line=dict(color="#94A3B8", width=1))
fig.update_layout(
    title="Correlation with Exam_Score (closer to ±1 means a stronger link)",
    xaxis=dict(title="correlation", range=[-0.1, 0.7]),
    yaxis=dict(title=""),
)
style_fig(fig, height=340, showlegend=False)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

takeaway(
    "<b>Attendance (0.58)</b> and <b>Hours_Studied (0.45)</b> lead. <b>Sleep hours</b> and "
    "<b>physical activity</b> sit close to zero, which is worth knowing: the model will not get "
    "much from them."
)

# --------------------------------------------------------------- scatter
st.write("")
section("Every dot is a student", "Pick a feature and see the fit")

left, right = st.columns([1.35, 1], gap="large")

with left:
    feature = st.selectbox(
        "Choose a feature",
        ["Attendance", "Hours_Studied", "Previous_Scores", "Sleep_Hours"],
        index=0,
        key="student_feature",
    )
    d = df[[feature, target]].dropna()
    sample = d.sample(min(2200, len(d)), random_state=42)
    slope, intercept = np.polyfit(d[feature], d[target], 1)
    xs = np.linspace(d[feature].min(), d[feature].max(), 60)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=sample[feature],
            y=sample[target],
            mode="markers",
            marker=dict(size=5, color="#A5B4FC", opacity=0.55, line=dict(width=0)),
            name="Students",
            hovertemplate=f"{feature}: %{{x}}<br>score: %{{y}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=slope * xs + intercept,
            mode="lines",
            line=dict(color=theme.ROSE, width=3),
            name="Regression line",
        )
    )
    fig.update_layout(
        title=f"{feature} against Exam_Score",
        xaxis_title=feature,
        yaxis_title="Exam_Score",
    )
    style_fig(fig, height=420)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        f"Slope = {slope:.3f}: one extra unit of {feature} is worth {slope:.3f} score points on average."
    )

with right:
    takeaway(
        f"Simple regression on <b>Attendance</b> alone gives R² = <b>{res['simple']['r2']:.3f}</b> "
        f"and an error of <b>{res['simple']['mae']:.2f}</b> score points. A fair starting point, but "
        "it explains only about a third of the variation."
    )
    takeaway(
        "The chart shows why: the points sit widely scattered around the line. One feature cannot "
        "describe a student's score, which is exactly what pushes us to multiple regression."
    )
    st.markdown(
        f"""<div class="card" style="font-size:13.5px;color:#334155;line-height:1.9">
        <b>Simple regression, as in the notebook:</b><br>
        <span style="font-family:Inter">Exam_Score = {res['simple']['intercept']:.2f} + {res['simple']['slope']:.3f} × Attendance</span><br>
        so 10 more attendance points ≈ <b>{res['simple']['slope'] * 10:.1f}</b> more score points.
        </div>""",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------ categories
st.write("")
section("The gaps are real but small", "Average score across category levels")

cat = st.selectbox(
    "Choose a categorical feature",
    list(res["category_orders"].keys()),
    index=0,
    key="student_category",
)
levels = res["category_orders"][cat]
means = res["category_means"][cat]
fig = go.Figure(
    go.Bar(
        x=levels,
        y=means,
        marker=dict(
            color=means,
            colorscale=[[0, "#DDD6FE"], [1, "#4F46E5"]],
            line=dict(width=0),
        ),
        text=[f"{v:.2f}" for v in means],
        textposition="outside",
        hovertemplate="%{x}: average %{y:.2f}<extra></extra>",
    )
)
fig.update_layout(
    title=f"Average Exam_Score by {cat}",
    yaxis=dict(title="Average score", range=[min(means) - 1.6, max(means) + 1.2]),
    xaxis_title=cat,
)
style_fig(fig, height=360, showlegend=False)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

spread = max(means) - min(means)
takeaway(
    f"The gap between the lowest and the highest level is only <b>{spread:.1f}</b> score points, "
    "and the boxes in the notebook overlap heavily. Categorical features add a little signal, but "
    "attendance and study hours still dominate."
)

# ------------------------------------------------------- model comparison
st.write("")
section("Three models on the same test set", "Same split, same evaluation")

keys = ["simple", "multiple", "poly"]
labels = [names[k] for k in keys]

metric = st.radio("Metric", ["MAE", "RMSE", "R²"], horizontal=True, key="student_metric")
metric_key = {"MAE": "mae", "RMSE": "rmse", "R²": "r2"}[metric]
values = [res[k][metric_key] for k in keys]
best_idx = int(np.argmax(values)) if metric == "R²" else int(np.argmin(values))

fig = go.Figure(
    go.Bar(
        x=labels,
        y=values,
        marker=dict(color=[REG_COLORS[l] for l in labels], line=dict(width=0)),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        hovertemplate="%{x}: %{y:.3f}<extra></extra>",
    )
)
fig.update_layout(
    title=f"{metric} per model · {'higher is better' if metric == 'R²' else 'lower is better'}",
    yaxis_title=metric,
    xaxis_title="",
    yaxis=dict(range=[0, max(values) * 1.25]),
)
style_fig(fig, height=380, showlegend=False)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

col1, col2 = st.columns(2, gap="large")
with col1:
    train = [res[k]["train_r2"] for k in keys]
    test = [res[k]["r2"] for k in keys]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Train R²", x=labels, y=train, marker_color="#C7D2FE",
                         text=[f"{v:.3f}" for v in train], textposition="outside"))
    fig.add_trace(go.Bar(name="Test R²", x=labels, y=test, marker_color=theme.INDIGO,
                         text=[f"{v:.3f}" for v in test], textposition="outside"))
    fig.update_layout(title="Train vs test · overfitting check", barmode="group",
                      yaxis=dict(title="R²", range=[0, 1]))
    style_fig(fig, height=380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("The polynomial scores higher on training and lower on test, which is what overfitting looks like.")

with col2:
    chosen = st.selectbox("Model for the detail", ["multiple", "poly", "simple"],
                          format_func=lambda k: names[k], key="student_model_detail")
    pred = res[chosen]["pred"]
    y_test = res["y_test"]
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=y_test, y=pred, mode="markers",
            marker=dict(size=5, color=REG_COLORS[names[chosen]], opacity=0.5, line=dict(width=0)),
            name="Predictions",
            hovertemplate="actual %{x}<br>predicted %{y:.2f}<extra></extra>",
        )
    )
    lo, hi = float(min(y_test.min(), pred.min())), float(max(y_test.max(), pred.max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                             line=dict(color=theme.ROSE, dash="dash"), name="Perfect prediction"))
    fig.update_layout(title=f"{names[chosen]} · actual against predicted",
                      xaxis_title="Actual score", yaxis_title="Predicted score")
    style_fig(fig, height=380)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("The closer the dots sit to the red line, the better the prediction.")

# ------------------------------------------------------------- residuals
st.write("")
section("Where the model misses", "Residuals of the best model")

residuals = res["y_test"] - res["multiple"]["pred"]
fig = go.Figure()
fig.add_trace(
    go.Scattergl(
        x=res["multiple"]["pred"],
        y=residuals,
        mode="markers",
        marker=dict(size=5, color=theme.VIOLET, opacity=0.45, line=dict(width=0)),
        name="Student",
        hovertemplate="predicted %{x:.1f}<br>error %{y:.1f}<extra></extra>",
    )
)
fig.add_hline(y=0, line=dict(color=theme.ROSE, width=2))
fig.update_layout(
    title="Multiple Linear · residuals against predictions",
    xaxis_title="Predicted score",
    yaxis_title="Error (actual − predicted)",
)
style_fig(fig, height=400)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
st.caption(
    "Most errors sit near zero, but a few students are off by a wide margin that the available "
    "features do not explain."
)

# -------------------------------------------------------------- takeaways
st.write("")
section("What this project shows", "Three lines are enough")

takeaway(
    f"<b>Result:</b> multiple linear regression wins — MAE <b>{res['multiple']['mae']:.3f}</b>, "
    f"RMSE <b>{res['multiple']['rmse']:.3f}</b>, R² <b>{res['multiple']['r2']:.3f}</b>. The polynomial "
    f"comes second (R² {res['poly']['r2']:.3f}) and the simple model is weakest (R² {res['simple']['r2']:.3f})."
)
takeaway(
    "<b>Why:</b> the 405 polynomial terms did not improve accuracy, because the relationship between "
    "the features and the score is close to a straight line. The train and test R² gap confirms that "
    "the extra complexity costs more than it gives."
)
takeaway(
    "<b>Limits:</b> the data is cross-sectional, not a time series, so no causal claim is possible; "
    "and the model learns the patterns of this sample, not of every student."
)
