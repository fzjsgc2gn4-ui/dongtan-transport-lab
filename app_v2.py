"""
동탄 교통 솔루션 랩 v2 (심화)
- 노선 지도 + 지역별 효과, 시간대별 배차, 똑버스(수요응답형) 대기 모델,
  자원배분 탐색(비용 대비 효과), 승객 도착 시뮬레이션, 정책 제안 자동 생성
- 실행:  streamlit run app_v2.py
"""
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="동탄 교통 솔루션 랩 v2", page_icon="🚌", layout="wide")

# ════════════════════════ 1. 기본 데이터 (여기를 수정하세요) ════════════════════════
ROUTES = ["H1", "H2"]
BANDS = ["출근(06∼09)", "낮(09∼17)", "퇴근(17∼20)", "저녁(20∼23)"]
BAND_HOURS = dict(zip(BANDS, [3, 8, 3, 3]))
PEAK = {"출근(06∼09)", "퇴근(17∼20)"}
TRIP_SHARE = dict(zip(BANDS, [0.30, 0.25, 0.30, 0.15]))      # 하루 이동의 시간대 분포 ※가정
DDOK_FACTOR = dict(zip(BANDS, [0.8, 1.0, 0.8, 0.6]))         # 똑버스 호출 수요의 시간대 가중 ※가정
ROUTE_COLOR = {"H1": [30, 136, 229], "H2": [67, 160, 71]}

# 노선 좌표: 카카오맵 화면(H1·H2)에서 지도 속 지명 위치를 기준으로 보정해 잡은 "대략적인" 좌표입니다.
# 정확한 좌표는 공공데이터포털(TAGO 버스 노선·정류소)에서 받아 CSV로 업로드하면 교체됩니다.
# H1: 동탄2차고지 ↔ 신동탄포레자이·율목초후문 (동탄 내부 노선, 평일 05:20∼22:25, 배차 25∼30분)
# H2: 장지동농협 ↔ 병점역후문 (평일 05:00∼21:54, 배차 20∼30분)
DEFAULT_PTS = pd.DataFrame(
    [
        ["H1", 1, "동탄2차고지", 37.1585, 127.1045],
        ["H1", 2, "장지지하차도", 37.1625, 127.1054],
        ["H1", 5, "", 37.1741, 127.1058],
        ["H1", 6, "", 37.1827, 127.1031],
        ["H1", 7, "", 37.1957, 127.0978],
        ["H1", 8, "동탄역", 37.2000, 127.0955],
        ["H1", 9, "", 37.2082, 127.0978],
        ["H1", 10, "", 37.2125, 127.0938],
        ["H1", 11, "", 37.2125, 127.0791],
        ["H1", 12, "", 37.2281, 127.0724],
        ["H1", 13, "", 37.2367, 127.0684],
        ["H1", 14, "신동탄포레자이·율목초후문", 37.2400, 127.0643],
        ["H2", 1, "장지동농협", 37.1615, 127.1172],
        ["H2", 2, "", 37.1620, 127.1110],
        ["H2", 3, "장지지하차도", 37.1625, 127.1054],
        ["H2", 5, "", 37.1668, 127.1166],
        ["H2", 6, "", 37.1813, 127.1191],
        ["H2", 7, "동탄호수자이", 37.1928, 127.1193],
        ["H2", 8, "", 37.2113, 127.1085],
        ["H2", 9, "", 37.2113, 127.0980],
        ["H2", 10, "동탄역", 37.2003, 127.0976],
        ["H2", 11, "", 37.1913, 127.0831],
        ["H2", 12, "", 37.2008, 127.0707],
        ["H2", 13, "", 37.2023, 127.0546],
        ["H2", 14, "", 37.2033, 127.0422],
        ["H2", 15, "", 37.2093, 127.0310],
        ["H2", 16, "병점역후문", 37.2108, 127.0360],
    ],
    columns=["route", "order", "name", "lat", "lon"],
)

# 생활권(지역) 데이터: 아래 값은 "예시"입니다. 인구·도보시간은 직접 수정하세요.
# 이용 노선: H1 / H2 / H1+H2(두 노선이 모두 지나는 곳) / 없음(사각지대)
DEFAULT_ZONES = pd.DataFrame(
    {
        "name": ["동탄역 일대", "동탄호수공원 일대", "장지동", "병점 인근", "동탄 북부(H1 북쪽 구간)", "동탄 남서(사각지대)", "동탄 북동 외곽(사각지대)"],
        "lat": [37.2000, 37.1930, 37.1640, 37.2060, 37.2250, 37.1700, 37.2150],
        "lon": [127.0955, 127.1130, 127.1090, 127.0400, 127.0720, 127.0750, 127.1180],
        "pop": [30000, 25000, 12000, 15000, 12000, 10000, 12000],
        "route": ["H1+H2", "H2", "H1+H2", "H2", "H1", "없음", "없음"],
        "walk": [5, 6, 8, 7, 8, 18, 15],
    }
)


# ════════════════════════ 2. 계산 모델 ════════════════════════
def route_wait(base_h, base_n, n, cv):
    """차량 수가 n대일 때 (배차간격, 평균 대기시간).
    배차간격 = 순환시간 ÷ 차량 수 (순환시간 = 현재 배차 × 현재 대수)
    평균 대기 = (h/2)·(1+cv²)  ← 승객 무작위 도착 가정, 배차가 불규칙할수록 증가"""
    h = min(base_h * base_n / max(n, 1), 60.0)
    return h, h / 2 * (1 + cv**2)


def route_n(r, band, sc, P):
    base = P[f"n_{r}"]
    n = base + sc[f"add_{r}"] if band in PEAK else base - sc[f"cut_{r}"]
    return max(1, n)


def evaluate(sc, P, zones, detail=False):
    """정책 시나리오 sc를 평가한다. 반환값의 시간 단위는 '분'(도보 + 대기)."""
    p_sp = P["p_sp"]
    dn = sc["ddok_n"]
    acc = dict(w=0.0, t=0.0, bw=0.0, bt=0.0, vt=0.0, pw=0.0, pt=0.0, ow=0.0, ot=0.0, dtrips=0.0)
    bands_info, zone_rows = {}, []
    cost = 0.0

    for band in BANDS:
        rw = {}
        for r in ROUTES:
            n = route_n(r, band, sc, P)
            h, w = route_wait(P[f"h_{r}"], P[f"n_{r}"], n, P["cv"])
            rw[r] = (h, w, n)
            cost += n * BAND_HOURS[band] * P["cost_bus"]

        # 똑버스: 호출 수요 / 처리 용량 → 가동률(ρ) → 대기시간 (대기행렬 형태, ρ→1이면 급증)
        dw, rho = None, 0.0
        if dn > 0:
            load = 0.0
            for z in zones:
                if z["route"] == "없음":
                    adopt = 1.0
                elif P["ddok_offpeak"] and band not in PEAK:
                    adopt = P["adopt"]
                else:
                    adopt = 0.0
                load += z["pop"] * (1 - p_sp) * adopt * P["call_rate"] / 1000 * DDOK_FACTOR[band]
            rho = min(load / (dn * P["trips_per_veh"]), 0.97)
            dw = min(P["ddok_max"], P["ddok_base"] / (1 - rho))
        bands_info[band] = {"route": rw, "ddok_wait": dw, "rho": rho}

        for z in zones:
            r = z["route"]
            if r == "없음":
                wait_r = P["alt_wait"]
            elif r == "H1+H2":   # 두 노선이 함께 다니면 합친 배차간격으로 계산
                h_c = 1 / (1 / rw["H1"][0] + 1 / rw["H2"][0])
                wait_r = h_c / 2 * (1 + P["cv"] ** 2)
            else:
                wait_r = rw[r][1]
            rt = z["walk"] + wait_r  # 노선버스(또는 대체수단) 이용 시
            serves = dn > 0 and (r == "없음" or (P["ddok_offpeak"] and band not in PEAK))
            use_ddok = False
            gen = rt
            if serves:
                dt = P["ddok_walk"] + dw
                if dt < rt:
                    gen, use_ddok = dt, True
            t = (1 - p_sp) * gen + p_sp * rt        # 스마트폰이 어려운 주민은 똑버스를 못 씀
            w = z["pop"] * P["trip_rate"] * TRIP_SHARE[band]

            acc["w"] += w
            acc["t"] += w * t
            acc["vt"] += w * rt
            if r == "없음":
                acc["bw"] += w
                acc["bt"] += w * t
            if band in PEAK:
                acc["pw"] += w
                acc["pt"] += w * t
            else:
                acc["ow"] += w
                acc["ot"] += w * t
            if use_ddok:
                acc["dtrips"] += w * (1 - p_sp)
            if detail:
                zone_rows.append({"지역": z["name"], "시간대": band, "w": w, "총소요": t, "노선이용시": rt})

    cost += dn * sum(BAND_HOURS.values()) * P["cost_ddok"]
    nan = float("nan")
    return {
        "avg": acc["t"] / acc["w"],
        "blind": acc["bt"] / acc["bw"] if acc["bw"] else nan,
        "vuln": acc["vt"] / acc["w"],
        "peak": acc["pt"] / acc["pw"] if acc["pw"] else nan,
        "off": acc["ot"] / acc["ow"] if acc["ow"] else nan,
        "cost": cost / 10000,          # 만원/일
        "total_w": acc["w"],
        "ddok_trips": acc["dtrips"],
        "bands": bands_info,
        "zones": pd.DataFrame(zone_rows) if detail else None,
    }


def scenario_defs(P):
    zero = dict(add_H1=0, add_H2=0, cut_H1=0, cut_H2=0, ddok_n=0)
    re = dict(zero, add_H1=P["add_H1"], add_H2=P["add_H2"], cut_H1=P["cut_H1"], cut_H2=P["cut_H2"])
    return {
        "A 현재": dict(zero),
        "B 노선 재배분": dict(re),
        "C 똑버스 보완": dict(zero, ddok_n=P["ddok_n"]),
        "D 병행": dict(re, ddok_n=P["ddok_n"]),
    }


def simulate_waits(headway, cv, n_pax=30000, seed=7):
    """실제로 승객을 무작위로 도착시켜 버스를 기다리게 한 대기시간 표본 (몬테카를로)."""
    rng = np.random.default_rng(seed)
    cv = max(cv, 0.05)
    gaps = rng.gamma(shape=1 / cv**2, scale=headway * cv**2, size=4000)
    bus_t = np.cumsum(gaps)
    t = rng.uniform(headway * 10, bus_t[-1] - headway * 10, n_pax)
    return bus_t[np.searchsorted(bus_t, t)] - t


def color_by_minutes(t, lo=10, hi=40):
    x = float(np.clip((t - lo) / (hi - lo), 0, 1))
    return [int(40 + 215 * x), int(190 * (1 - x) + 30), 60, 190]


def build_deck(pts, zone_times, zones):
    layers = []
    for r, g in pts.groupby("route"):
        g = g.sort_values("order")
        col = ROUTE_COLOR.get(r, [120, 120, 120])
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=[{"path": [[a, b] for a, b in zip(g["lon"], g["lat"])], "color": col, "name": r, "info": "노선"}],
                get_path="path", get_color="color", width_min_pixels=4, pickable=True,
            )
        )
        stops = g[g["name"].astype(str) != ""]
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=[{"lon": x, "lat": y, "name": n, "info": f"{r} 정류장", "color": col} for x, y, n in zip(stops["lon"], stops["lat"], stops["name"])],
                get_position="[lon, lat]", get_fill_color="color", get_radius=70, pickable=True,
            )
        )
    recs = []
    for z in zones:
        t = zone_times.get(z["name"], 0)
        recs.append(
            {"lon": z["lon"], "lat": z["lat"], "name": z["name"], "radius": float(np.sqrt(z["pop"]) * 4),
             "color": color_by_minutes(t), "info": f"평균 총소요 {t:.1f}분 / 인구 {int(z['pop']):,}명"}
        )
    layers.insert(0, pdk.Layer("ScatterplotLayer", data=recs, get_position="[lon, lat]", get_fill_color="color",
                               get_radius="radius", pickable=True))
    view = pdk.ViewState(latitude=37.195, longitude=127.085, zoom=11.3, pitch=0, bearing=0)
    return pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                    tooltip={"html": "<b>{name}</b><br/>{info}"})


def show_map(deck):
    """두 지도의 크기·확대 정도를 같게 맞추기 위해 높이를 고정한다."""
    try:
        st.pydeck_chart(deck, height=460)
    except TypeError:          # 구버전 Streamlit
        st.pydeck_chart(deck)


# ════════════════════════ 3. 사이드바 ════════════════════════
P = {}
with st.sidebar:
    st.header("① 현재 운행 현황")
    st.caption("대수와 배차는 노선 앱 화면 기준 (H1 4대·25∼30분 → 27.5, H2 5대·20∼30분 → 25).")
    for r, n0, h0 in [("H1", 4, 27.5), ("H2", 5, 25.0)]:
        P[f"n_{r}"] = st.number_input(f"{r} 운행 대수", 1, 20, n0, key=f"n_{r}")
        P[f"h_{r}"] = st.slider(f"{r} 평균 배차(분)", 10.0, 60.0, h0, 0.5, key=f"h_{r}")
    P["cv"] = st.slider("배차 불규칙도 (0=정시)", 0.0, 1.0, 0.3, 0.05)

    st.header("② 정책 레버")
    st.caption("출퇴근 시간대 증차 / 낮·저녁 감차 / 똑버스 투입")
    P["add_H1"] = st.slider("H1 출퇴근 추가 대수", 0, 4, 1)
    P["add_H2"] = st.slider("H2 출퇴근 추가 대수", 0, 4, 1)
    P["cut_H1"] = st.slider("H1 낮·저녁 감차 대수", 0, 3, 1)
    P["cut_H2"] = st.slider("H2 낮·저녁 감차 대수", 0, 3, 1)
    P["ddok_n"] = st.slider("똑버스 투입 대수", 0, 12, 6)
    P["ddok_offpeak"] = st.checkbox("노선 지역도 낮·저녁엔 똑버스 이용 허용", True)

    with st.expander("③ 가정값 (수정 가능)"):
        P["p_sp"] = st.slider("스마트폰 이용 어려운 주민(%)", 0, 60, 15) / 100
        P["trip_rate"] = st.number_input("1인당 하루 대중교통 이동 횟수", 0.02, 1.0, 0.15, 0.01)
        P["alt_wait"] = st.number_input("사각지대 대체수단 대기(분)", 5, 60, 25)
        P["ddok_walk"] = st.number_input("똑버스 탑승 도보(분)", 0, 10, 2)
        P["ddok_base"] = st.number_input("똑버스 기본 호출 대기(분)", 1, 30, 6)
        P["ddok_max"] = st.number_input("똑버스 최대 대기(분)", 10, 90, 45)
        P["trips_per_veh"] = st.number_input("똑버스 1대 시간당 처리 건수", 1.0, 8.0, 3.0, 0.5)
        P["call_rate"] = st.number_input("호출률(인구 1,000명당 시간당 호출)", 0.05, 3.0, 0.5, 0.05)
        P["adopt"] = st.slider("노선 지역 주민의 똑버스 이용 비율(낮·저녁)", 0.0, 1.0, 0.1, 0.05)
        P["cost_bus"] = st.number_input("노선버스 시간당 운행비(원)", 10000, 300000, 70000, 5000)
        P["cost_ddok"] = st.number_input("똑버스 시간당 운행비(원)", 10000, 300000, 45000, 5000)
    st.caption("※ 운행비·호출률 등은 가정값입니다. 근거 자료를 찾으면 교체하세요.")

# ════════════════════════ 4. 데이터 편집 ════════════════════════
st.title("🚌 동탄 교통 솔루션 랩 v2")
st.caption("한정된 버스 자원을 노선버스(H1·H2)와 똑버스에 어떻게 나눠야 가장 효과적인지 데이터로 검증합니다.")

with st.expander("📍 지역·노선 데이터 편집 (예시값입니다. 실제 값으로 바꿔 주세요)", expanded=False):
    st.markdown("**지역별 인구·이용 노선·정류장까지 도보시간**")
    zones_df = st.data_editor(
        DEFAULT_ZONES, num_rows="dynamic", use_container_width=True,
        column_config={
            "name": "지역", "lat": "위도", "lon": "경도",
            "pop": st.column_config.NumberColumn("인구(명)", min_value=0),
            "route": st.column_config.SelectboxColumn("이용 노선", options=["H1", "H2", "H1+H2", "없음"]),
            "walk": st.column_config.NumberColumn("정류장까지 도보(분)", min_value=0),
        },
    )
    st.markdown("**노선 좌표 (CSV 업로드 시 교체)**  형식: `route,order,name,lat,lon` (정류장이 아닌 경유점은 name 비움)")
    up = st.file_uploader("노선 좌표 CSV", type="csv")
    st.download_button("CSV 양식 내려받기", DEFAULT_PTS.to_csv(index=False).encode("utf-8-sig"), "route_points_template.csv")

pts = DEFAULT_PTS
if up is not None:
    try:
        tmp = pd.read_csv(up)
        assert {"route", "order", "name", "lat", "lon"} <= set(tmp.columns)
        tmp["name"] = tmp["name"].fillna("")
        pts = tmp
    except Exception:
        st.error("CSV 형식이 맞지 않아 기본 노선을 사용합니다. 열 이름을 확인하세요.")

zones_df = zones_df.dropna(subset=["name", "lat", "lon", "pop", "route", "walk"])
zones = zones_df.to_dict("records")
if not zones:
    st.warning("지역 데이터가 비어 있습니다. 위 표에 지역을 한 개 이상 입력하세요.")
    st.stop()

# ════════════════════════ 5. 시나리오 평가 ════════════════════════
SC = scenario_defs(P)
RES = {name: evaluate(sc, P, zones, detail=True) for name, sc in SC.items()}
base = RES["A 현재"]

rows = []
for name, r in RES.items():
    saved_h = r["total_w"] * (base["avg"] - r["avg"]) / 60          # 하루 절감 시간(인·시간)
    dcost = r["cost"] - base["cost"]
    rows.append({
        "시나리오": name,
        "전체 평균 총소요(분)": r["avg"],
        "사각지대 총소요(분)": r["blind"],
        "출퇴근 총소요(분)": r["peak"],
        "낮·저녁 총소요(분)": r["off"],
        "디지털 취약층 총소요(분)": r["vuln"],
        "일 운행비용(만원)": r["cost"],
        "추가 비용(만원/일)": dcost,
        "하루 절감시간(인·시간)": saved_h,
        "절감 1시간당 비용(원)": (dcost * 10000 / saved_h) if saved_h > 0.01 and dcost > 0 else float("nan"),
        "똑버스 이용 건수/일": r["ddok_trips"],
    })
TABLE = pd.DataFrame(rows).set_index("시나리오")

# ════════════════════════ 6. 본문 탭 ════════════════════════
tabs = st.tabs(["1. 노선·지도", "2. 시간대별 배차", "3. 시나리오 비교", "4. 지역별 효과",
                "5. 자원배분 탐색", "6. 승객 시뮬레이션", "7. 정책 제안"])

# ── 1. 노선·지도 ──
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("이동 불편 경험 (설문)", "10명 중 9명")
    c2.metric("버스 배차 대기", "20∼30분")
    c3.metric("H2 차량 / 운행횟수", "-35.7% / -42.6%")
    c4.metric("똑버스 만족도", "81%")
    st.caption("※ 1·2차 프로젝트 자료 수치입니다. 발표 전 원문 쪽수와 대조하세요. "
               "노선 앱 기준(평일, 기점 출발): H1 동탄2차고지↔신동탄포레자이 05:20∼22:25·배차 25∼30분·4대 / H2 장지동농협↔병점역후문 05:00∼21:54·배차 20∼30분·5대.")
    pick = st.selectbox("오른쪽 지도에 표시할 시나리오", list(RES.keys()), index=3)
    zt_base = RES["A 현재"]["zones"].assign(wt=lambda d: d["w"] * d["총소요"]).groupby("지역")[["wt", "w"]].sum()
    zt_pick = RES[pick]["zones"].assign(wt=lambda d: d["w"] * d["총소요"]).groupby("지역")[["wt", "w"]].sum()
    zbase = (zt_base["wt"] / zt_base["w"]).to_dict()
    zpick = (zt_pick["wt"] / zt_pick["w"]).to_dict()
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**현재 (A)**")
        show_map(build_deck(pts, zbase, zones))
    with m2:
        st.markdown(f"**{pick}**")
        show_map(build_deck(pts, zpick, zones))
    st.caption("원의 색: 초록 = 도보+대기 짧음, 빨강 = 김(10분∼40분 기준). 원의 크기: 인구. "
               "선: H1(파랑)·H2(초록). 좌표·인구는 예시값이므로 지역 데이터 표에서 수정하세요.")

# ── 2. 시간대별 배차 ──
with tabs[1]:
    st.subheader("시간대별 평균 대기시간과 배차간격")
    recs = []
    for name, r in RES.items():
        for band, info in r["bands"].items():
            for rt, (h, w, n) in info["route"].items():
                recs.append({"시나리오": name, "시간대": band, "노선": rt, "배차(분)": h, "평균 대기(분)": w, "운행 대수": n})
    dfb = pd.DataFrame(recs)
    metric = st.radio("지표", ["평균 대기(분)", "배차(분)", "운행 대수"], horizontal=True)
    fig = px.bar(dfb, x="시간대", y=metric, color="시나리오", facet_col="노선", barmode="group",
                 category_orders={"시간대": BANDS}, text_auto=".1f")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**똑버스 가동률과 호출 대기시간**")
    drec = []
    for name in ["C 똑버스 보완", "D 병행"]:
        for band, info in RES[name]["bands"].items():
            if info["ddok_wait"] is not None:
                drec.append({"시나리오": name, "시간대": band, "호출 대기(분)": info["ddok_wait"], "가동률(%)": info["rho"] * 100})
    if drec:
        dd = pd.DataFrame(drec)
        fig = go.Figure()
        fig.add_bar(x=dd["시간대"], y=dd["호출 대기(분)"], name="호출 대기(분)")
        fig.add_scatter(x=dd["시간대"], y=dd["가동률(%)"], name="가동률(%)", yaxis="y2", mode="lines+markers")
        fig.update_layout(height=340, yaxis2=dict(overlaying="y", side="right", range=[0, 100]))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("가동률이 높아질수록(수요 > 처리능력) 호출 대기가 급격히 늘어납니다. 똑버스는 '대수가 부족하면 오히려 불편'해질 수 있다는 점을 보여줍니다.")
    else:
        st.info("사이드바에서 똑버스 대수를 1대 이상으로 설정하세요.")

# ── 3. 시나리오 비교 ──
with tabs[2]:
    st.subheader("정책 시나리오 비교")
    cols = st.columns(4)
    for col, (name, row) in zip(cols, TABLE.iterrows()):
        d = row["전체 평균 총소요(분)"] - TABLE.loc["A 현재", "전체 평균 총소요(분)"]
        col.metric(name, f"{row['전체 평균 총소요(분)']:.1f}분", f"{d:+.1f}분" if name != "A 현재" else None, delta_color="inverse")
    metric = st.selectbox("비교 지표", [c for c in TABLE.columns if c != "똑버스 이용 건수/일"])
    fig = px.bar(TABLE.reset_index(), x="시나리오", y=metric, color="시나리오", text_auto=".1f")
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    fair = TABLE[["사각지대 총소요(분)", "디지털 취약층 총소요(분)", "전체 평균 총소요(분)"]].reset_index().melt("시나리오", var_name="집단", value_name="분")
    fig2 = px.bar(fair, x="시나리오", y="분", color="집단", barmode="group", text_auto=".1f", title="누구에게 도움이 되는가? (집단별 총소요)")
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(TABLE.round(1), use_container_width=True)

# ── 4. 지역별 효과 ──
with tabs[3]:
    st.subheader("지역별 총소요시간 변화 (현재 vs 정책)")
    target = st.selectbox("비교할 시나리오", list(RES.keys())[1:], index=2, key="zone_sc")
    comp = []
    for name in ["A 현재", target]:
        zz = RES[name]["zones"].assign(wt=lambda d: d["w"] * d["총소요"]).groupby("지역")[["wt", "w"]].sum()
        for z, v in (zz["wt"] / zz["w"]).items():
            comp.append({"지역": z, "시나리오": name, "총소요(분)": v})
    cd = pd.DataFrame(comp)
    fig = px.bar(cd, x="지역", y="총소요(분)", color="시나리오", barmode="group", text_auto=".1f")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    piv = cd.pivot(index="지역", columns="시나리오", values="총소요(분)")
    piv["변화(분)"] = piv[target] - piv["A 현재"]
    st.dataframe(piv.round(1), use_container_width=True)
    st.caption("음수(-)는 소요시간 감소. 사각지대는 똑버스 효과가 크고, 노선 재배분 지역은 출퇴근 개선 vs 낮 시간 악화가 함께 나타납니다.")

# ── 5. 자원배분 탐색 ──
with tabs[4]:
    st.subheader("예산 안에서 가장 효과적인 자원 배분 찾기")
    st.caption("출퇴근 증차·낮 감차·똑버스 대수의 모든 조합을 계산해 비용 대비 효과가 좋은 조합을 찾습니다.")
    budget = st.slider("허용 추가 비용 상한 (만원/일)", -50, 200, 30, 5)
    grid = []
    for a1 in range(0, 4):
        for a2 in range(0, 4):
            for c1 in range(0, min(3, P["n_H1"] - 1) + 1):
                for c2 in range(0, min(3, P["n_H2"] - 1) + 1):
                    for dn in range(0, 13):
                        sc = dict(add_H1=a1, add_H2=a2, cut_H1=c1, cut_H2=c2, ddok_n=dn)
                        r = evaluate(sc, P, zones)
                        grid.append({"H1 증차": a1, "H2 증차": a2, "H1 감차": c1, "H2 감차": c2, "똑버스": dn,
                                     "전체 평균(분)": r["avg"], "사각지대(분)": r["blind"], "취약층(분)": r["vuln"],
                                     "추가비용(만원/일)": r["cost"] - base["cost"]})
    G = pd.DataFrame(grid)
    ok = G[G["추가비용(만원/일)"] <= budget].sort_values("전체 평균(분)")
    fig = px.scatter(G, x="추가비용(만원/일)", y="전체 평균(분)", color="똑버스", opacity=0.55,
                     color_continuous_scale="Viridis", hover_data=["H1 증차", "H2 증차", "H1 감차", "H2 감차"])
    fig.add_vline(x=budget, line_dash="dash", line_color="red")
    fig.add_scatter(x=[0], y=[base["avg"]], mode="markers", marker=dict(size=14, color="black", symbol="x"), name="현재")
    cur = RES["D 병행"]
    fig.add_scatter(x=[cur["cost"] - base["cost"]], y=[cur["avg"]], mode="markers",
                    marker=dict(size=14, color="red", symbol="star"), name="사이드바 선택(D)")
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)
    if ok.empty:
        st.warning("이 예산에서 가능한 조합이 없습니다. 상한을 올려 보세요.")
    else:
        st.markdown(f"**예산 {budget}만원/일 이내 상위 5개 조합**")
        st.dataframe(ok.head(5).round(1).reset_index(drop=True), use_container_width=True)
        best = ok.iloc[0]
        st.success(
            f"최적 조합: H1 출퇴근 +{int(best['H1 증차'])}·낮 -{int(best['H1 감차'])}, "
            f"H2 출퇴근 +{int(best['H2 증차'])}·낮 -{int(best['H2 감차'])}, 똑버스 {int(best['똑버스'])}대 → "
            f"전체 평균 {base['avg']:.1f}분 → {best['전체 평균(분)']:.1f}분"
        )

# ── 6. 승객 시뮬레이션 ──
with tabs[5]:
    st.subheader("승객이 실제로 얼마나 기다릴까? (무작위 도착 시뮬레이션)")
    c1, c2, c3 = st.columns(3)
    sim_route = c1.selectbox("노선", ROUTES, index=1)
    sim_band = c2.selectbox("시간대", BANDS, index=1)
    sim_sc = c3.selectbox("비교 시나리오", list(RES.keys())[1:], index=2)
    ha = RES["A 현재"]["bands"][sim_band]["route"][sim_route][0]
    hb = RES[sim_sc]["bands"][sim_band]["route"][sim_route][0]
    wa, wb = simulate_waits(ha, P["cv"]), simulate_waits(hb, P["cv"], seed=11)
    fig = go.Figure()
    fig.add_histogram(x=wa, name=f"현재 (배차 {ha:.0f}분)", opacity=0.6, xbins=dict(size=2), histnorm="percent")
    fig.add_histogram(x=wb, name=f"{sim_sc} (배차 {hb:.0f}분)", opacity=0.6, xbins=dict(size=2), histnorm="percent")
    fig.update_layout(barmode="overlay", height=400, xaxis_title="대기시간(분)", yaxis_title="승객 비율(%)")
    st.plotly_chart(fig, use_container_width=True)
    stat = pd.DataFrame({
        "평균(분)": [wa.mean(), wb.mean()], "중앙값(분)": [np.median(wa), np.median(wb)],
        "상위 10% 대기(분)": [np.percentile(wa, 90), np.percentile(wb, 90)],
        "20분 초과 비율(%)": [(wa > 20).mean() * 100, (wb > 20).mean() * 100],
        "30분 초과 비율(%)": [(wa > 30).mean() * 100, (wb > 30).mean() * 100],
    }, index=["현재", sim_sc]).round(1)
    st.dataframe(stat, use_container_width=True)
    st.caption("평균보다 '상위 10% 대기'와 '20분 초과 비율'이 설문의 '20∼30분 대기' 체감을 더 잘 보여줍니다.")

# ── 7. 정책 제안 ──
with tabs[6]:
    st.subheader("분석 결과 자동 정리")
    cand = TABLE.drop(index="A 현재")
    best_eff = cand["전체 평균 총소요(분)"].idxmin()
    b = TABLE.loc[best_eff]
    a = TABLE.loc["A 현재"]
    gain = a["전체 평균 총소요(분)"] - b["전체 평균 총소요(분)"]
    worse = [n for n, row in cand.iterrows() if row["낮·저녁 총소요(분)"] > a["낮·저녁 총소요(분)"] + 0.05]
    report = f"""# 동탄 교통 정책 시뮬레이션 결과

## 입력 조건
- H1 {P['n_H1']}대 / 배차 {P['h_H1']}분, H2 {P['n_H2']}대 / 배차 {P['h_H2']}분, 배차 불규칙도 {P['cv']}
- 정책: H1 출퇴근 +{P['add_H1']}·낮 -{P['cut_H1']}, H2 출퇴근 +{P['add_H2']}·낮 -{P['cut_H2']}, 똑버스 {P['ddok_n']}대
- 스마트폰 이용 어려운 주민 {P['p_sp']:.0%} 가정

## 핵심 결과
- 가장 효과가 큰 시나리오: **{best_eff}**
- 전체 평균 총소요: {a['전체 평균 총소요(분)']:.1f}분 → {b['전체 평균 총소요(분)']:.1f}분 ({gain:.1f}분 단축)
- 사각지대 주민: {a['사각지대 총소요(분)']:.1f}분 → {b['사각지대 총소요(분)']:.1f}분
- 출퇴근: {a['출퇴근 총소요(분)']:.1f}분 → {b['출퇴근 총소요(분)']:.1f}분 / 낮·저녁: {a['낮·저녁 총소요(분)']:.1f}분 → {b['낮·저녁 총소요(분)']:.1f}분
- 디지털 취약층: {a['디지털 취약층 총소요(분)']:.1f}분 → {b['디지털 취약층 총소요(분)']:.1f}분
- 하루 추가 비용: {b['추가 비용(만원/일)']:+.1f}만원 / 하루 절감 시간: {b['하루 절감시간(인·시간)']:.0f}인·시간

## 정책 방향
- 노선버스: 주요 이동축과 출퇴근 수요 담당 (피크 시간대 집중 배차)
- 똑버스: 교통 사각지대와 낮·저녁 시간대 보완
- 디지털 취약층을 위한 전화 호출, 정류장 호출 단말 등 이용 장벽 완화 필요

## 한계
- 인구·도보시간·호출률·운행비는 가정 또는 예시값이며 실제 데이터로 보정이 필요함
- 노선 좌표는 대략적 위치이며, 수요응답형 교통의 실제 경로 최적화는 반영하지 않음
"""
    st.markdown(report)
    if worse:
        st.warning(f"주의: {', '.join(worse)} 시나리오는 낮·저녁 시간대 소요시간이 현재보다 늘어납니다. 똑버스 대수를 함께 늘리는 보완이 필요합니다.")
    buf = io.StringIO()
    TABLE.round(2).to_csv(buf)
    c1, c2 = st.columns(2)
    c1.download_button("정책 제안 리포트(.md)", report.encode("utf-8"), "dongtan_policy_report.md")
    c2.download_button("시나리오 비교표(.csv)", buf.getvalue().encode("utf-8-sig"), "dongtan_scenarios.csv")
