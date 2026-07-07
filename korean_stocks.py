import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
import pdfplumber
import io
import requests
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

st.set_page_config(page_title="국내 주식 대시보드", page_icon="📈", layout="wide")

STOCKS = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "LG에너지솔루션": "373220.KS",
    "삼성바이오로직스": "207940.KS",
    "현대차": "005380.KS",
    "셀트리온": "068270.KS",
    "POSCO홀딩스": "005490.KS",
    "KB금융": "105560.KS",
    "신한지주": "055550.KS",
    "카카오": "035720.KS",
}

# corpcode.csv에서 추출한 corp_code 매핑
CORP_CODES = {
    "삼성전자":       "00126380",
    "SK하이닉스":     "00164779",
    "LG에너지솔루션": "01515323",
    "삼성바이오로직스":"00877059",
    "현대차":         "00164742",
    "셀트리온":       "00413046",
    "POSCO홀딩스":    "00155319",
    "KB금융":         "00688996",
    "신한지주":       "00382199",
    "카카오":         "00258801",
}

DART_REPORT_TYPES = {
    "전체": "",
    "정기공시": "A",
    "주요사항보고": "B",
    "발행공시": "C",
    "지분공시": "D",
    "기타공시": "E",
    "외부감사관련": "F",
    "펀드공시": "G",
    "자산유동화": "H",
    "거래소공시": "I",
    "공정위공시": "J",
}

# ── 사이드바 ───────────────────────────────────────────────
st.sidebar.header("⚙️ 설정")
period_map = {"1개월": "1mo", "3개월": "3mo", "6개월": "6mo", "1년": "1y"}
period_label = st.sidebar.selectbox("조회 기간", list(period_map.keys()), index=2)
period = period_map[period_label]
selected_stocks = st.sidebar.multiselect("종목 선택", list(STOCKS.keys()), default=list(STOCKS.keys()))

st.sidebar.divider()
st.sidebar.header("🤖 AI 챗봇 설정")
api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")

st.sidebar.divider()
st.sidebar.header("📋 OpenDart 설정")
dart_api_key = st.sidebar.text_input("OpenDart API Key", type="password", placeholder="발급받은 키 입력")

st.sidebar.divider()
st.sidebar.header("📧 이메일 설정")
smtp_provider = st.sidebar.selectbox(
    "메일 서비스",
    ["Gmail", "Naver", "Daum/Kakao", "직접 입력"],
    key="smtp_provider"
)
SMTP_PRESETS = {
    "Gmail":       ("smtp.gmail.com", 587),
    "Naver":       ("smtp.naver.com", 587),
    "Daum/Kakao":  ("smtp.daum.net", 465),
    "직접 입력":   ("", 587),
}
preset_host, preset_port = SMTP_PRESETS[smtp_provider]
if smtp_provider == "직접 입력":
    smtp_host = st.sidebar.text_input("SMTP 서버", placeholder="smtp.example.com")
    smtp_port = st.sidebar.number_input("포트", value=587, min_value=1, max_value=65535)
else:
    smtp_host = preset_host
    smtp_port = preset_port
sender_email = st.sidebar.text_input("발신자 이메일", placeholder="your@email.com")
sender_password = st.sidebar.text_input("앱 비밀번호", type="password", placeholder="앱 비밀번호 입력")

if not selected_stocks:
    st.warning("종목을 하나 이상 선택해주세요.")
    st.stop()

# ── 데이터 수집 함수 ───────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_stock_data(tickers_tuple, period):
    def fetch_one(item):
        name, ticker = item
        try:
            hist = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            return name, {"hist": hist}
        except Exception:
            return name, {"hist": pd.DataFrame()}

    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(fetch_one, tickers_tuple))
    return dict(results)

@st.cache_data(ttl=600)
def fetch_news(tickers_tuple):
    news_all = {}
    for name, ticker in tickers_tuple:
        try:
            t = yf.Ticker(ticker)
            raw = t.news or []
            articles = []
            for item in raw[:8]:
                content = item.get("content", {})
                title = content.get("title", "") or item.get("title", "")
                summary = content.get("summary", "") or ""
                pub_time = content.get("pubDate", "") or ""
                provider = content.get("provider", {})
                publisher = provider.get("displayName", "") if isinstance(provider, dict) else ""
                url = ""
                click_url = content.get("clickThroughUrl", {})
                if isinstance(click_url, dict):
                    url = click_url.get("url", "")
                if not url:
                    canonical = content.get("canonicalUrl", {})
                    if isinstance(canonical, dict):
                        url = canonical.get("url", "")
                if title:
                    articles.append({"title": title, "summary": summary,
                                     "publisher": publisher, "pub_time": pub_time, "url": url})
            news_all[name] = articles
        except Exception:
            news_all[name] = []
    return news_all

@st.cache_data(ttl=600)
def fetch_dart_disclosures(dart_key, corp_code, bgn_de, end_de, pblntf_ty="", page_count=20):
    """OpenDart 공시 목록 조회"""
    url = "https://opendart.fss.or.kr/api/list.json"
    params = {
        "crtfc_key": dart_key,
        "corp_code": corp_code,
        "bgn_de": bgn_de,
        "end_de": end_de,
        "page_no": 1,
        "page_count": page_count,
    }
    if pblntf_ty:
        params["pblntf_ty"] = pblntf_ty
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        result = resp.json()
        if result.get("status") == "000":
            return result.get("list", []), None
        else:
            return [], result.get("message", "알 수 없는 오류")
    except Exception as e:
        return [], str(e)

selected_tickers = {k: STOCKS[k] for k in selected_stocks}

with st.spinner("주식 데이터 수집 중..."):
    data = fetch_stock_data(tuple(selected_tickers.items()), period)

# ── 헬퍼 함수 ─────────────────────────────────────────────
def build_stock_context(data, selected_stocks, period_label):
    lines = [f"[주식 데이터 요약 - 조회 기간: {period_label}]"]
    for name in selected_stocks:
        hist = data[name]["hist"]
        if hist.empty:
            continue
        current = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current
        change_pct = (current - prev) / prev * 100
        high = float(hist["High"].max())
        low = float(hist["Low"].min())
        vol_avg = int(hist["Volume"].mean())
        ret = float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100)
        lines.append(
            f"- {name}: 현재가 ₩{current:,.0f} (전일대비 {change_pct:+.2f}%) | "
            f"기간수익률 {ret:+.2f}% | 고가 ₩{high:,.0f} | 저가 ₩{low:,.0f} | 평균거래량 {vol_avg:,}"
        )
    return "\n".join(lines)

def build_news_context(news_data):
    lines = ["[수집된 기업 뉴스]"]
    for name, articles in news_data.items():
        if not articles:
            continue
        lines.append(f"\n▶ {name}")
        for a in articles[:4]:
            lines.append(f"  - {a['title']} ({a['publisher']})")
            if a["summary"]:
                lines.append(f"    요약: {a['summary'][:200]}")
    return "\n".join(lines)

def build_dart_context(dart_disclosures):
    if not dart_disclosures:
        return ""
    lines = ["[OpenDart 공시 정보]"]
    for name, items in dart_disclosures.items():
        if not items:
            continue
        lines.append(f"\n▶ {name}")
        for d in items[:5]:
            lines.append(f"  - [{d.get('rcept_dt','')}] {d.get('report_nm','')} (제출: {d.get('flr_nm','')})")
    return "\n".join(lines)

def extract_pdf_text(uploaded_file):
    pages = []
    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append(f"[{i+1}페이지]\n{text}")
    return "\n\n".join(pages)

# ══════════════════════════════════════════════════════════
# 탭 구성
# ══════════════════════════════════════════════════════════
st.title("📈 국내 주식 대시보드")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 주식 대시보드", "📰 기업 뉴스", "📋 공시 정보", "🤖 AI 챗봇", "📧 보고서 발송"])

# ──────────────────────────────────────────────────────────
# TAB 1: 주식 대시보드
# ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("현재가 현황")
    cols = st.columns(min(5, len(selected_stocks)))
    for i, name in enumerate(selected_stocks):
        hist = data[name]["hist"]
        if hist.empty:
            cols[i % 5].metric(name, "데이터 없음")
            continue
        current = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current
        change_pct = (current - prev) / prev * 100
        cols[i % 5].metric(name, f"₩{current:,.0f}", f"{change_pct:+.2f}%")

    st.divider()

    st.subheader("주가 추이 (정규화)")
    fig = go.Figure()
    for name in selected_stocks:
        hist = data[name]["hist"]
        if not hist.empty:
            normalized = (hist["Close"] / hist["Close"].iloc[0]) * 100
            fig.add_trace(go.Scatter(x=hist.index, y=normalized, name=name, mode="lines"))
    fig.update_layout(
        yaxis_title="정규화 주가 (시작일=100)", xaxis_title="날짜",
        height=450, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader(f"{period_label} 수익률 비교")
    returns = []
    for name in selected_stocks:
        hist = data[name]["hist"]
        if not hist.empty and len(hist) > 1:
            ret = float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100)
            returns.append({"종목": name, "수익률(%)": round(ret, 2)})
    if returns:
        df_ret = pd.DataFrame(returns).sort_values("수익률(%)", ascending=True)
        colors = ["#ef4444" if v < 0 else "#22c55e" for v in df_ret["수익률(%)"]]
        fig2 = go.Figure(go.Bar(
            x=df_ret["수익률(%)"], y=df_ret["종목"], orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in df_ret["수익률(%)"]],
            textposition="outside",
        ))
        fig2.update_layout(height=400, xaxis_title="수익률 (%)")
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    st.subheader("캔들차트 & 거래량")
    selected_for_vol = st.selectbox("종목 선택", selected_stocks, key="vol_select")
    hist_vol = data[selected_for_vol]["hist"]
    if not hist_vol.empty:
        fig3 = go.Figure()
        fig3.add_trace(go.Candlestick(
            x=hist_vol.index,
            open=hist_vol["Open"], high=hist_vol["High"],
            low=hist_vol["Low"], close=hist_vol["Close"],
            name="캔들차트",
        ))
        fig3.update_layout(height=400, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig3, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(hist_vol["Volume"].rename("거래량"))
        with col2:
            st.dataframe(
                hist_vol[["Open","High","Low","Close","Volume"]].tail(10)
                .rename(columns={"Open":"시가","High":"고가","Low":"저가","Close":"종가","Volume":"거래량"})
                .style.format("{:,.0f}"),
                use_container_width=True,
            )

    st.caption(f"데이터 출처: Yahoo Finance | 업데이트: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# ──────────────────────────────────────────────────────────
# TAB 2: 기업 뉴스
# ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("📰 기업 뉴스")

    news_stock = st.selectbox(
        "뉴스를 볼 종목 선택",
        ["전체 보기"] + selected_stocks,
        key="news_select",
    )

    with st.spinner("뉴스 수집 중..."):
        news_data = fetch_news(tuple(selected_tickers.items()))

    st.session_state["news_data"] = news_data

    def render_news(name, articles):
        if not articles:
            st.info(f"{name}: 수집된 뉴스가 없습니다.")
            return
        st.markdown(f"### {name}")
        for a in articles:
            col_txt, col_time = st.columns([5, 1])
            with col_txt:
                if a["url"]:
                    st.markdown(f"**[{a['title']}]({a['url']})**")
                else:
                    st.markdown(f"**{a['title']}**")
                if a["summary"]:
                    st.caption(a["summary"][:300])
            with col_time:
                pub = a["pub_time"]
                if pub:
                    try:
                        dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
                        st.caption(dt.strftime("%m/%d %H:%M"))
                    except Exception:
                        st.caption(pub[:10])
                if a["publisher"]:
                    st.caption(f"📌 {a['publisher']}")
            st.divider()

    if news_stock == "전체 보기":
        for name in selected_stocks:
            render_news(name, news_data.get(name, []))
    else:
        render_news(news_stock, news_data.get(news_stock, []))

# ──────────────────────────────────────────────────────────
# TAB 3: 공시 정보 (OpenDart)
# ──────────────────────────────────────────────────────────
with tab3:
    st.subheader("📋 공시 정보 (OpenDart)")

    if not dart_api_key:
        st.info("사이드바에 OpenDart API Key를 입력하면 공시 정보를 조회할 수 있습니다.")
        st.markdown(
            "🔑 API Key 발급: [OpenDart 개발자센터](https://opendart.fss.or.kr/intro/main.do) → 인증키 신청/관리"
        )
    else:
        # 조회 옵션
        col_opt1, col_opt2, col_opt3, col_opt4 = st.columns([2, 1, 1, 1])
        with col_opt1:
            dart_stock = st.selectbox("종목 선택", selected_stocks, key="dart_stock")
        with col_opt2:
            report_type_label = st.selectbox("공시 유형", list(DART_REPORT_TYPES.keys()), key="dart_type")
            report_type = DART_REPORT_TYPES[report_type_label]
        with col_opt3:
            date_range = st.selectbox(
                "조회 기간",
                ["최근 1개월", "최근 3개월", "최근 6개월", "최근 1년"],
                key="dart_period"
            )
        with col_opt4:
            page_count = st.selectbox("건수", [10, 20, 30, 50], index=1, key="dart_count")

        # 날짜 계산
        today = datetime.today()
        delta_map = {"최근 1개월": 30, "최근 3개월": 90, "최근 6개월": 180, "최근 1년": 365}
        bgn_date = (today - timedelta(days=delta_map[date_range])).strftime("%Y%m%d")
        end_date = today.strftime("%Y%m%d")

        corp_code = CORP_CODES.get(dart_stock, "")

        if st.button("🔍 공시 조회", type="primary", key="dart_search"):
            with st.spinner(f"{dart_stock} 공시 정보 조회 중..."):
                disclosures, err = fetch_dart_disclosures(
                    dart_api_key, corp_code, bgn_date, end_date, report_type, page_count
                )
                st.session_state["dart_result"] = (dart_stock, disclosures, err)

        # 결과 표시
        dart_result = st.session_state.get("dart_result")
        if dart_result:
            result_name, disclosures, err = dart_result
            if err:
                st.error(f"조회 오류: {err}")
            elif not disclosures:
                st.warning(f"{result_name}: 조회된 공시가 없습니다. (기간: {bgn_date} ~ {end_date})")
            else:
                st.success(f"**{result_name}** 공시 {len(disclosures)}건 조회됨 ({bgn_date} ~ {end_date})")

                # 챗봇용 세션 저장
                st.session_state.setdefault("dart_disclosures", {})
                st.session_state["dart_disclosures"][result_name] = disclosures

                # 테이블 표시
                df_dart = pd.DataFrame([{
                    "접수일자": d.get("rcept_dt", ""),
                    "공시유형": d.get("pblntf_ty_nm", ""),
                    "보고서명": d.get("report_nm", ""),
                    "제출인": d.get("flr_nm", ""),
                    "비고": d.get("rm", ""),
                } for d in disclosures])

                # 접수번호로 DART 원문 링크 생성
                for i, d in enumerate(disclosures):
                    rcept_no = d.get("rcept_no", "")
                    if rcept_no:
                        df_dart.at[i, "보고서명"] = f"[{d.get('report_nm','')}](https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rcept_no})"

                st.dataframe(
                    df_dart,
                    use_container_width=True,
                    column_config={
                        "보고서명": st.column_config.Column(width="large"),
                        "접수일자": st.column_config.Column(width="small"),
                        "공시유형": st.column_config.Column(width="small"),
                        "제출인": st.column_config.Column(width="small"),
                        "비고": st.column_config.Column(width="small"),
                    },
                    hide_index=True,
                )

                # 유형별 통계
                st.divider()
                st.markdown("##### 공시 유형 분포")
                type_counts = df_dart["공시유형"].value_counts().reset_index()
                type_counts.columns = ["유형", "건수"]
                fig_dart = go.Figure(go.Bar(
                    x=type_counts["유형"], y=type_counts["건수"],
                    marker_color="#3b82f6",
                    text=type_counts["건수"], textposition="outside",
                ))
                fig_dart.update_layout(height=300, xaxis_title="공시 유형", yaxis_title="건수")
                st.plotly_chart(fig_dart, use_container_width=True)

# ──────────────────────────────────────────────────────────
# TAB 4: AI 챗봇
# ──────────────────────────────────────────────────────────
with tab4:
    st.subheader("🤖 AI 주식 챗봇")

    if not api_key:
        st.info("사이드바에 OpenAI API Key를 입력하면 챗봇을 사용할 수 있습니다.")
    else:
        # PDF 업로드
        st.markdown("##### 📄 PDF 문서 업로드 (선택)")
        col_up, col_del = st.columns([5, 1])
        with col_up:
            uploaded_pdf = st.file_uploader(
                "PDF 업로드", type=["pdf"], label_visibility="collapsed", key="pdf_uploader"
            )
        with col_del:
            if st.button("대화 초기화", type="secondary"):
                st.session_state.chat_messages = []
                st.session_state.pdf_text = ""
                st.session_state.pdf_name = ""
                st.rerun()

        if uploaded_pdf:
            if st.session_state.get("pdf_name") != uploaded_pdf.name:
                with st.spinner(f"'{uploaded_pdf.name}' 파싱 중..."):
                    st.session_state.pdf_text = extract_pdf_text(uploaded_pdf)
                    st.session_state.pdf_name = uploaded_pdf.name
                    st.session_state.chat_messages = []
            st.success(f"📄 **{uploaded_pdf.name}** 로드 완료")
        else:
            st.session_state.setdefault("pdf_text", "")
            st.session_state.setdefault("pdf_name", "")

        pdf_text = st.session_state.get("pdf_text", "")
        news_data_cached = st.session_state.get("news_data", {})
        dart_disclosures = st.session_state.get("dart_disclosures", {})
        total_news = sum(len(v) for v in news_data_cached.values())
        total_dart = sum(len(v) for v in dart_disclosures.values())

        # 컨텍스트 현황
        with st.expander("📋 챗봇이 참고하는 정보", expanded=False):
            ctx_cols = st.columns(4)
            ctx_cols[0].metric("주식 데이터", f"{len(selected_stocks)}개 종목")
            ctx_cols[1].metric("뉴스 기사", f"{total_news}건")
            ctx_cols[2].metric("공시 정보", f"{total_dart}건")
            ctx_cols[3].metric("PDF 문서", "✅ 로드됨" if pdf_text else "없음")

        st.divider()

        # 시스템 프롬프트 구성
        stock_ctx = build_stock_context(data, selected_stocks, period_label)
        news_ctx = build_news_context(news_data_cached)
        dart_ctx = build_dart_context(dart_disclosures)

        system_parts = [
            "당신은 한국 주식 시장 전문 AI 애널리스트입니다.",
            "아래 정보를 바탕으로 사용자 질문에 한국어로 답변하세요.",
            "데이터에 없는 내용은 추측하지 말고, 투자 권유가 아닌 정보 제공임을 명심하세요.",
            "",
            stock_ctx,
            "",
            news_ctx,
        ]
        if dart_ctx:
            system_parts += ["", dart_ctx]
        if pdf_text:
            system_parts += [
                "",
                f"[업로드된 PDF 문서]\n{pdf_text[:12000]}{'...(이하 생략)' if len(pdf_text) > 12000 else ''}",
            ]
        SYSTEM_PROMPT = "\n".join(system_parts)

        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        hints = ["삼성전자 최근 성과 어때요?"]
        if total_news > 0:
            hints.append("최근 뉴스 주목할 내용은?")
        if total_dart > 0:
            hints.append("최근 공시 내용 요약해줘")
        if pdf_text:
            hints.append("PDF 핵심 내용 요약해줘")

        if prompt := st.chat_input(" / ".join(hints)):
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("답변 생성 중..."):
                    try:
                        client = OpenAI(api_key=api_key)
                        messages_to_send = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            *st.session_state.chat_messages,
                        ]
                        response = client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=messages_to_send,
                            temperature=0.3,
                            max_tokens=1500,
                        )
                        answer = response.choices[0].message.content
                        st.markdown(answer)
                        st.session_state.chat_messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        err = str(e)
                        if "api_key" in err.lower() or "authentication" in err.lower():
                            st.error("API Key가 올바르지 않습니다. 사이드바에서 확인해주세요.")
                        else:
                            st.error(f"오류 발생: {err}")

# ──────────────────────────────────────────────────────────
# TAB 5: 보고서 발송
# ──────────────────────────────────────────────────────────
with tab5:
    st.subheader("📧 보고서 작성 및 이메일 발송")

    # ── 보고서 생성 함수 ──────────────────────────────────
    def build_html_report(data, selected_stocks, period_label, news_data, ai_summary=""):
        now_str = datetime.now().strftime("%Y년 %m월 %d일 %H:%M")

        # 주가 테이블 행 생성
        stock_rows = ""
        for name in selected_stocks:
            hist = data[name]["hist"]
            if hist.empty:
                continue
            current = float(hist["Close"].iloc[-1])
            prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current
            chg_pct = (current - prev) / prev * 100
            ret = float((hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100)
            color = "#ef4444" if chg_pct < 0 else "#22c55e"
            arrow = "▼" if chg_pct < 0 else "▲"
            stock_rows += f"""
            <tr>
              <td style="padding:8px 12px;font-weight:600;">{name}</td>
              <td style="padding:8px 12px;text-align:right;">₩{current:,.0f}</td>
              <td style="padding:8px 12px;text-align:right;color:{color};font-weight:600;">{arrow} {abs(chg_pct):.2f}%</td>
              <td style="padding:8px 12px;text-align:right;color:{'#ef4444' if ret<0 else '#22c55e'};font-weight:600;">{ret:+.2f}%</td>
            </tr>"""

        # 뉴스 항목 생성
        news_rows = ""
        for name in selected_stocks:
            articles = news_data.get(name, [])[:3]
            for a in articles:
                title = a["title"]
                url = a.get("url", "")
                publisher = a.get("publisher", "")
                pub = a.get("pub_time", "")
                try:
                    dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
                    pub_str = dt.strftime("%m/%d %H:%M")
                except Exception:
                    pub_str = pub[:10] if pub else ""
                link = f'<a href="{url}" style="color:#3b82f6;text-decoration:none;">{title}</a>' if url else title
                news_rows += f"""
                <tr>
                  <td style="padding:6px 12px;font-weight:600;white-space:nowrap;">{name}</td>
                  <td style="padding:6px 12px;">{link}</td>
                  <td style="padding:6px 12px;white-space:nowrap;color:#9ca3af;font-size:12px;">{publisher}</td>
                  <td style="padding:6px 12px;white-space:nowrap;color:#9ca3af;font-size:12px;">{pub_str}</td>
                </tr>"""

        ai_section = ""
        if ai_summary:
            ai_section = f"""
            <div style="background:#1e293b;border-left:4px solid #3b82f6;padding:16px 20px;margin:24px 0;border-radius:0 8px 8px 0;">
              <h3 style="margin:0 0 10px;color:#93c5fd;">🤖 AI 분석 요약</h3>
              <p style="margin:0;color:#e2e8f0;line-height:1.7;white-space:pre-wrap;">{ai_summary}</p>
            </div>"""

        html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>국내 주식 리포트</title>
</head>
<body style="margin:0;padding:0;background:#0f172a;font-family:'Malgun Gothic',Arial,sans-serif;color:#e2e8f0;">
  <div style="max-width:720px;margin:0 auto;padding:24px 16px;">

    <!-- 헤더 -->
    <div style="background:linear-gradient(135deg,#1e40af,#7c3aed);padding:28px 32px;border-radius:12px;margin-bottom:24px;">
      <h1 style="margin:0 0 6px;font-size:24px;color:#fff;">📈 국내 주식 데일리 리포트</h1>
      <p style="margin:0;color:#bfdbfe;font-size:14px;">{now_str} 기준 | 조회 기간: {period_label}</p>
    </div>

    <!-- 주가 현황 -->
    <div style="background:#1e293b;border-radius:12px;padding:20px;margin-bottom:24px;">
      <h2 style="margin:0 0 16px;font-size:18px;color:#f1f5f9;">📊 현재가 현황</h2>
      <table style="width:100%;border-collapse:collapse;">
        <thead>
          <tr style="border-bottom:1px solid #334155;">
            <th style="padding:8px 12px;text-align:left;color:#94a3b8;font-size:13px;">종목</th>
            <th style="padding:8px 12px;text-align:right;color:#94a3b8;font-size:13px;">현재가</th>
            <th style="padding:8px 12px;text-align:right;color:#94a3b8;font-size:13px;">전일대비</th>
            <th style="padding:8px 12px;text-align:right;color:#94a3b8;font-size:13px;">{period_label} 수익률</th>
          </tr>
        </thead>
        <tbody>{stock_rows}
        </tbody>
      </table>
    </div>

    {ai_section}

    <!-- 뉴스 -->
    <div style="background:#1e293b;border-radius:12px;padding:20px;margin-bottom:24px;">
      <h2 style="margin:0 0 16px;font-size:18px;color:#f1f5f9;">📰 주요 뉴스</h2>
      <table style="width:100%;border-collapse:collapse;">
        <thead>
          <tr style="border-bottom:1px solid #334155;">
            <th style="padding:6px 12px;text-align:left;color:#94a3b8;font-size:13px;">종목</th>
            <th style="padding:6px 12px;text-align:left;color:#94a3b8;font-size:13px;">제목</th>
            <th style="padding:6px 12px;text-align:left;color:#94a3b8;font-size:13px;">출처</th>
            <th style="padding:6px 12px;text-align:left;color:#94a3b8;font-size:13px;">시각</th>
          </tr>
        </thead>
        <tbody>{news_rows if news_rows else '<tr><td colspan="4" style="padding:12px;color:#64748b;text-align:center;">뉴스 탭에서 먼저 뉴스를 수집해주세요.</td></tr>'}
        </tbody>
      </table>
    </div>

    <!-- 푸터 -->
    <div style="text-align:center;color:#475569;font-size:12px;padding:8px 0;">
      본 리포트는 정보 제공 목적이며 투자 권유가 아닙니다. | 데이터 출처: Yahoo Finance
    </div>
  </div>
</body>
</html>"""
        return html

    def send_email(host, port, sender, password, recipient, subject, html_body):
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = recipient
        msg.attach(MIMEText(html_body, "html", "utf-8"))

        use_ssl = port == 465
        try:
            if use_ssl:
                ctx = ssl.create_default_context()
                with smtplib.SMTP_SSL(host, port, context=ctx, timeout=15) as server:
                    server.login(sender, password)
                    server.sendmail(sender, recipient, msg.as_string())
            else:
                with smtplib.SMTP(host, port, timeout=15) as server:
                    server.ehlo()
                    server.starttls(context=ssl.create_default_context())
                    server.login(sender, password)
                    server.sendmail(sender, recipient, msg.as_string())
            return True, None
        except smtplib.SMTPAuthenticationError:
            return False, "인증 실패: 이메일/앱 비밀번호를 확인해주세요."
        except smtplib.SMTPException as e:
            return False, f"SMTP 오류: {e}"
        except Exception as e:
            return False, f"연결 오류: {e}"

    # ── UI ───────────────────────────────────────────────
    email_ready = sender_email and sender_password and smtp_host
    if not email_ready:
        st.info("사이드바에서 이메일 설정(발신자 이메일, 앱 비밀번호)을 입력해주세요.")

    col_r1, col_r2 = st.columns([3, 2])
    with col_r1:
        recipient_email = st.text_input(
            "수신자 이메일",
            placeholder="recipient@email.com",
            help="보고서를 받을 이메일 주소"
        )
        report_subject = st.text_input(
            "메일 제목",
            value=f"[주식 리포트] {datetime.now().strftime('%Y-%m-%d')} 국내 주식 현황"
        )
    with col_r2:
        report_stocks = st.multiselect(
            "보고서에 포함할 종목",
            selected_stocks,
            default=selected_stocks,
            key="report_stocks"
        )
        include_ai = st.checkbox("AI 분석 요약 포함 (OpenAI API Key 필요)", value=bool(api_key))

    st.divider()

    # 미리보기 + 발송
    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        preview_btn = st.button("👁️ 보고서 미리보기", use_container_width=True)
    with col_btn2:
        send_btn = st.button(
            "📨 보고서 발송",
            type="primary",
            use_container_width=True,
            disabled=not (email_ready and recipient_email and report_stocks),
        )

    news_for_report = st.session_state.get("news_data", {})

    if preview_btn or send_btn:
        if not report_stocks:
            st.warning("보고서에 포함할 종목을 선택해주세요.")
            st.stop()

        ai_summary = ""
        if include_ai and api_key:
            with st.spinner("AI 분석 요약 생성 중..."):
                try:
                    client = OpenAI(api_key=api_key)
                    stock_ctx = build_stock_context(data, report_stocks, period_label)
                    news_ctx = build_news_context({k: news_for_report.get(k, []) for k in report_stocks})
                    resp = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": (
                                "당신은 한국 주식 시장 전문 AI 애널리스트입니다. "
                                "제공된 주가 데이터와 뉴스를 바탕으로 300자 내외의 간결한 시장 분석 요약을 작성하세요. "
                                "투자 권유가 아닌 정보 제공임을 명심하세요."
                            )},
                            {"role": "user", "content": f"{stock_ctx}\n\n{news_ctx}\n\n위 내용을 바탕으로 주요 시황과 주목할 포인트를 요약해주세요."},
                        ],
                        temperature=0.4,
                        max_tokens=600,
                    )
                    ai_summary = resp.choices[0].message.content
                except Exception as e:
                    st.warning(f"AI 요약 생성 실패 (보고서는 계속 진행): {e}")

        report_html = build_html_report(
            data, report_stocks, period_label, news_for_report, ai_summary
        )

        if preview_btn:
            st.markdown("##### 📄 보고서 미리보기")
            st.components.v1.html(report_html, height=700, scrolling=True)

        if send_btn:
            with st.spinner(f"'{recipient_email}' 으로 발송 중..."):
                ok, err_msg = send_email(
                    smtp_host, smtp_port,
                    sender_email, sender_password,
                    recipient_email, report_subject, report_html
                )
            if ok:
                st.success(f"✅ 보고서가 **{recipient_email}** 으로 성공적으로 발송되었습니다!")
                st.balloons()
            else:
                st.error(f"발송 실패: {err_msg}")

    # 앱 비밀번호 안내
    with st.expander("💡 앱 비밀번호 발급 방법"):
        st.markdown("""
**Gmail 앱 비밀번호 발급**
1. Google 계정 → 보안 → 2단계 인증 활성화
2. 보안 → 앱 비밀번호 → 앱/기기 선택 후 생성
3. 생성된 16자리 비밀번호를 사이드바에 입력

**Naver 앱 비밀번호 발급**
1. 네이버 로그인 → 내 정보 → 보안설정
2. 2단계 인증 설정 후 앱 비밀번호 발급

**Daum/Kakao**
1. Daum 메일 설정 → POP3/IMAP 설정 → SMTP 허용
        """)
