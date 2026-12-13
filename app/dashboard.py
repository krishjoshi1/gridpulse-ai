"""GridPulse AI operator dashboard:  streamlit run app/dashboard.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "inference"))
from predict import NTLPredictor, DEMO

st.set_page_config(page_title="GridPulse AI", page_icon="⚡", layout="wide")


@st.cache_resource
def load():
    z = np.load(DEMO)
    d = {k: z[k] for k in z.files}
    model = NTLPredictor()
    d["p"] = model.predict(d["X"])
    return d, model


d, model = load()
st.title("⚡ GridPulse AI — smart-meter theft screening")
st.caption("Demo on 600 test meters the model never trained on. Meter readings are synthetic, driven by real POSOCO state demand.")

table = pd.DataFrame({"meter": d["meter_id"], "state": d["state"], "discom": d["discom"], "category": d["category"],
                      "probability": d["p"].round(3)})
table["risk"] = [model.risk(p) for p in d["p"]]

c = st.columns([1, 1, 2])
state = c[0].selectbox("State", ["All"] + sorted(table.state.unique()))
cat = c[1].selectbox("Category", ["All"] + sorted(table.category.unique()))
thr = c[2].slider("Alert threshold", 0.05, 0.99, float(round(min(model.threshold, 0.99), 2)), 0.01)
view = table[((state == "All") | (table.state == state)) & ((cat == "All") | (table.category == cat))]
flagged = view[view.probability >= thr].sort_values("probability", ascending=False)

k = st.columns(4)
k[0].metric("Meters screened", f"{len(view):,}")
k[1].metric("Flagged for inspection", f"{len(flagged):,}")
k[2].metric("Share of visits saved", f"{(1 - len(flagged) / max(len(view), 1)):.0%}")
k[3].metric("Model", "1D-CNN" if model.name == "cnn" else model.name)

left, right = st.columns([2, 3])
left.subheader("Inspection list")
left.dataframe(flagged, hide_index=True, width="stretch", height=380)
left.subheader("Flags by state")
if len(flagged):
    left.bar_chart(flagged.groupby("state").size())

right.subheader("Meter detail")
if len(view) == 0:
    st.stop()
options = list(flagged.meter) + [m for m in view.meter if m not in set(flagged.meter)]
meter = right.selectbox("Meter", options)
i = int(np.where(d["meter_id"] == meter)[0][0])
right.markdown(f"**{meter}** · {d['discom'][i]} · {d['category'][i]} — probability **{d['p'][i]:.3f}** → **{model.risk(d['p'][i])}**")
days = pd.to_datetime(d["dates"])
curve = pd.DataFrame({"date": days, "kWh": d["kwh"][i].astype(float)})
right.altair_chart(alt.Chart(curve).mark_line(color="#0f8b8d").encode(x="date:T", y="kWh:Q").properties(height=260), width="stretch")
imp = model.day_importance(d["X"][i])
a = pd.DataFrame({"date": days, "importance": imp})
right.altair_chart(alt.Chart(a).mark_area(color="#d1495b", opacity=0.5).encode(x="date:T", y="importance:Q").properties(height=120), width="stretch")
right.caption("Red area: days that influenced the score most (gradient x input).")
with right.expander("Ground truth (demo only)"):
    st.write("Theft: **%s** %s" % ("yes" if d["y"][i] else "no", d["theft_type"][i] or d["confuser"][i]))
st.info("A flag is a reason to inspect, never proof of theft.")
