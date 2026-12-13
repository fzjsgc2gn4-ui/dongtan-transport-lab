"""
동탄 교통 솔루션 랩 v1
- H1·H2 배차 조정, 똑버스 보완, 병행 정책의 효과를 비교하는 기본 시뮬레이터
- 실행:  streamlit run app_v1.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="동탄 교통 솔루션 랩 v1", page_icon="🚌", layout="wide")


# ───────────────────────── 계산 함수 ─────────────────────────
def avg_wait(headway_min: float, cv: float) -> float:
    """승객이 무작위로 도착할 때 평균 대기시간(분).
    배차가 완벽히 일정(cv=0)하면 간격/2, 불규칙할수록 늘어난다: (h/2)*(1+cv²)"""
    return headway_min / 2 * (1 + cv**2)


def headway_after(base_h: float, base_n: int, new_n: int) -> float:
    """차량 수가 바뀌면 배차간격은 (순환시간 ÷ 차량 수)로 바뀐다.
    순환시간 = 현재 배차간격 × 현재 차량 수"""
    cycle = base_h * base_n
    return min(cycle / max(new_n, 1), 60.0)


def ddok_time(n: int, p) -> float | None:
    """똑버스 이용 시 (도보 + 호출 대기). 차량이 많을수록 대기가 줄어든다."""
    if n <= 0:
        return None
    return p["ddok_walk"] + p["ddok_base"] + p["ddok_k"] / n


def evaluate(add1: int, add2: int, ddok_n: int, p) -> dict:
    n1, n2 = p["n1"] + add1, p["n2"] + add2
    h1 = headway_after(p["h1"], p["n1"], n1)
    h2 = headway_after(p["h2"], p["n2"], n2)
    w1, w2 = avg_wait(h1, p["cv"]), avg_wait(h2, p["cv"])
    route_wait = p["share_h1"] * w1 + (1 - p["share_h1"]) * w2

    # 노선버스 접근 가능 지역 주민
    normal_time = p["route_walk"] + route_wait

    # 사각지대 주민: 정류장까지 멀어서 도보가 길다
    blind_route = p["blind_walk"] + route_wait
    d = ddok_time(ddok_n, p)
    if d is None:
        blind_time = blind_route
    else:  # 스마트폰 이용이 어려운 비율(p_sp)은 똑버스를 못 쓰고 기존 방식 유지
        blind_time = (1 - p["p_sp"]) * min(d, blind_route) + p["p_sp"] * blind_route

    overall = (1 - p["blind_share"]) * normal_time + p["blind_share"] * blind_time
    cost = (n1 + n2) * p["hours"] * p["cost_bus"] + ddok_n * p["hours"] * p["cost_ddok"]
    return {
        "H1 배차(분)": h1, "H2 배차(분)": h2,
        "노선버스 평균대기(분)": route_wait,
        "사각지대 총소요(분)": blind_time,
        "전체 평균 총소요(분)": overall,
        "일 운행비용(만원)": cost / 10000,
    }


# ───────────────────────── 사이드바: 입력값 ─────────────────────────
with st.sidebar:
    st.header("① 현재 운행 현황")
    st.caption("노선 앱(카카오맵 등) 화면의 값을 입력하세요. 배차 20∼30분이면 중간값 25를 씁니다.")
    n1 = st.number_input("H1 운행 대수", 1, 20, 4)
    h1 = st.slider("H1 평균 배차간격(분)", 10.0, 60.0, 27.5, 0.5)
    n2 = st.number_input("H2 운행 대수", 1, 20, 5)
    h2 = st.slider("H2 평균 배차간격(분)", 10.0, 60.0, 25.0, 0.5)
    share_h1 = st.slider("H1 이용 비중(%)", 0, 100, 50) / 100
    cv = st.slider("배차 불규칙도 (0=정시, 0.5=들쭉날쭉)", 0.0, 1.0, 0.3, 0.05)

    st.header("② 정책 선택")
    add1 = st.slider("H1 추가 투입 대수", 0, 4, 1)
    add2 = st.slider("H2 추가 투입 대수", 0, 4, 1)
    ddok_n = st.slider("똑버스 투입 대수", 0, 10, 3)

    with st.expander("③ 가정값 (수정 가능)"):
        blind_share = st.slider("교통 사각지대 거주 비율(%)", 0, 60, 20) / 100
        route_walk = st.number_input("일반 지역 정류장까지 도보(분)", 1, 30, 5)
        blind_walk = st.number_input("사각지대 정류장까지 도보(분)", 5, 40, 15)
        ddok_walk = st.number_input("똑버스 탑승 도보(분)", 0, 10, 2)
        ddok_base = st.number_input("똑버스 기본 호출 대기(분)", 1, 30, 8)
        ddok_k = st.number_input("똑버스 대기 민감도(클수록 차량 부족에 취약)", 5, 100, 30)
        p_sp = st.slider("스마트폰 이용 어려운 주민 비율(%)", 0, 60, 15) / 100
        hours = st.number_input("일 운행시간(시간)", 8, 20, 17)
        cost_bus = st.number_input("노선버스 시간당 운행비(원) ※가정", 10000, 300000, 70000, 5000)
        cost_ddok = st.number_input("똑버스 시간당 운행비(원) ※가정", 10000, 300000, 45000, 5000)

P = dict(n1=n1, h1=h1, n2=n2, h2=h2, share_h1=share_h1, cv=cv, blind_share=blind_share,
         route_walk=route_walk, blind_walk=blind_walk, ddok_walk=ddok_walk,
         ddok_base=ddok_base, ddok_k=ddok_k, p_sp=p_sp, hours=hours,
         cost_bus=cost_bus, cost_ddok=cost_ddok)

scenarios = {
    "A 현재": evaluate(0, 0, 0, P),
    "B 배차 조정": evaluate(add1, add2, 0, P),
    "C 똑버스 보완": evaluate(0, 0, ddok_n, P),
    "D 병행": evaluate(add1, add2, ddok_n, P),
}
df = pd.DataFrame(scenarios).T
df.index.name = "시나리오"
base = df.loc["A 현재"]

# ───────────────────────── 본문 ─────────────────────────
st.title("🚌 동탄 교통 솔루션 랩 v1")
st.caption("한정된 버스 자원을 어떻게 배분해야 대기시간과 접근성이 가장 개선되는지 비교합니다.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1. 문제 현황", "2. H1·H2 배차 개선", "3. 똑버스 시뮬레이션", "4. 정책 비교", "5. 정책 제안"]
)

with tab1:
    st.subheader("우리가 조사한 동탄 교통문제")
    st.caption("※ 1·2차 프로젝트 자료의 수치입니다. 발표 전 원문 페이지와 대조해 주세요.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("이동 불편 경험 (설문)", "10명 중 9명")
    c2.metric("버스 배차 대기", "20∼30분")
    c3.metric("H2 차량 수 / 운행 횟수", "-35.7% / -42.6%")
    c4.metric("똑버스 이용자 만족도", "81%")
    st.info(
        "핵심 질문: 운수종사자 부족으로 버스를 늘리기 어렵다면, "
        "한정된 차량을 H1·H2 노선과 똑버스에 어떻게 나눠야 가장 효과적일까?"
    )
    st.markdown(
        f"현재 입력값 기준 **H1 평균 대기 {avg_wait(h1, cv):.1f}분 / H2 평균 대기 {avg_wait(h2, cv):.1f}분**, "
        f"사각지대 주민의 정류장 도달 + 대기는 **약 {base['사각지대 총소요(분)']:.0f}분**입니다."
    )

with tab2:
    st.subheader("H1·H2 배차 간격을 조정하면?")
    rows = []
    for k in range(0, 6):
        rows.append({"추가 대수": k, "노선": "H1", "평균 대기(분)": avg_wait(headway_after(h1, n1, n1 + k), cv)})
        rows.append({"추가 대수": k, "노선": "H2", "평균 대기(분)": avg_wait(headway_after(h2, n2, n2 + k), cv)})
    fig = px.line(pd.DataFrame(rows), x="추가 대수", y="평균 대기(분)", color="노선", markers=True)
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("차량을 추가할수록 대기시간은 줄지만, 줄어드는 폭은 점점 작아집니다(수확체감).")
    s = scenarios["B 배차 조정"]
    st.success(
        f"선택한 정책(H1 +{add1}대, H2 +{add2}대): H1 배차 {base['H1 배차(분)']:.1f}→{s['H1 배차(분)']:.1f}분, "
        f"H2 배차 {base['H2 배차(분)']:.1f}→{s['H2 배차(분)']:.1f}분"
    )

with tab3:
    st.subheader("똑버스를 추가하면 사각지대는 얼마나 나아질까?")
    rows = []
    for k in range(0, 11):
        r = evaluate(0, 0, k, P)
        rows.append({"똑버스 대수": k, "사각지대 총소요(분)": r["사각지대 총소요(분)"]})
    fig = px.line(pd.DataFrame(rows), x="똑버스 대수", y="사각지대 총소요(분)", markers=True)
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.warning(
        f"스마트폰 이용이 어려운 주민 {p_sp:.0%}는 똑버스를 이용하기 어렵다고 가정했습니다. "
        "그래서 차량을 아무리 늘려도 사각지대 소요시간이 일정 수준 아래로는 내려가지 않습니다."
    )

with tab4:
    st.subheader("네 가지 정책 시나리오 비교")
    metric = st.selectbox("비교 지표", ["전체 평균 총소요(분)", "사각지대 총소요(분)", "노선버스 평균대기(분)", "일 운행비용(만원)"])
    fig = px.bar(df.reset_index(), x="시나리오", y=metric, color="시나리오", text_auto=".1f")
    fig.update_layout(height=380, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    show = df.copy()
    show["전체 평균 개선(분)"] = base["전체 평균 총소요(분)"] - df["전체 평균 총소요(분)"]
    show["추가 비용(만원/일)"] = df["일 운행비용(만원)"] - base["일 운행비용(만원)"]
    st.dataframe(show.round(1), use_container_width=True)

with tab5:
    st.subheader("분석 결과 자동 정리")
    best = df["전체 평균 총소요(분)"].idxmin()
    b = df.loc[best]
    gain = base["전체 평균 총소요(분)"] - b["전체 평균 총소요(분)"]
    extra = b["일 운행비용(만원)"] - base["일 운행비용(만원)"]
    st.markdown(
        f"""
**결론:** 입력한 조건에서는 **{best}** 시나리오가 전체 평균 총소요시간을 가장 많이 줄입니다.

- 전체 평균 총소요: {base['전체 평균 총소요(분)']:.1f}분 → **{b['전체 평균 총소요(분)']:.1f}분** (약 {gain:.1f}분 단축)
- 사각지대 주민: {base['사각지대 총소요(분)']:.1f}분 → **{b['사각지대 총소요(분)']:.1f}분**
- 하루 운행비용 변화: **{extra:+.1f}만원**
- 정책 방향: 주요 이동축·출퇴근 수요는 노선버스가, 교통 사각지대는 똑버스가 보완하는 역할 분담

**한계:** 평균 대기시간 공식과 똑버스 대기 모델은 단순화한 가정입니다. 실제 이용 데이터로 보정이 필요합니다.
"""
    )
