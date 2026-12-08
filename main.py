"""실제 자료 수집 → 역할별 LLM 분석 → 일일 시황 저장. 실행: python main.py"""

import argparse
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# 바꿀 설정은 이곳에 모았습니다. 인증 값은 .env에서 읽습니다.
ROOT = Path(__file__).resolve().parent
KST = ZoneInfo("Asia/Seoul")
DEFAULT_MODEL = "gpt-6-luna"
MAX_AGE_HOURS = 120  # 주말을 포함한 자료 허용 범위
MAX_SOURCE_CHARS = 20000
TELEGRAM_CHANNELS = {
    "shmstory": {
        "korea": ["마감 시황", "마감시황"],
        "global": ["해외 증시", "해외증시", "주요 지표"],
    },
    "hedgecat0301": {"global": ["장 시작 전", "장시작 전"]},
}
KCIF_URL = "https://www.kcif.or.kr/annual/reportList"
NAVER_RESEARCH_URL = "https://stock.naver.com/research/daily"
NAVER_DATA_URL = "https://stock.naver.com/api/stockSecurity/researches/v2/market"
NAVER_KEYWORD = "장마감"
USER_AGENT = "DailyMarketBrief"


class DataModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(DataModel):
    id: str
    name: str
    market: str
    title: str
    url: str
    published_at: str
    content_scope: str
    text: str


class AnalysisPoint(DataModel):
    observation: str
    interpretation: str
    watch: str
    source_ids: list[str]


class Analysis(DataModel):
    points: list[AnalysisPoint] = Field(min_length=1)


class Paragraph(DataModel):
    text: str
    source_ids: list[str]


class Report(DataModel):
    title: str
    summary: list[Paragraph] = Field(min_length=1)
    korea: list[Paragraph] = Field(min_length=1)
    global_market: list[Paragraph] = Field(min_length=1)
    risks: list[Paragraph] = Field(min_length=1)
    review_notes: list[str]


def load_environment(env_path: Path | None):
    if env_path:
        if not env_path.is_file():
            raise ValueError("지정한 .env 파일이 없습니다.")
        load_dotenv(env_path, override=False, encoding="utf-8-sig")
        return
    load_dotenv(ROOT / ".env", override=False, encoding="utf-8-sig")
    # 현재 PC의 기존 프로젝트 설정을 재사용합니다. DB나 발송 코드는 실행하지 않습니다.
    existing_env = ROOT.parent / "config" / ".env"
    if existing_env.is_file():
        load_dotenv(existing_env, override=False, encoding="utf-8-sig")


def fresh(published: datetime, now: datetime) -> bool:
    return now - timedelta(hours=MAX_AGE_HOURS) <= published <= now


def make_source(name, market, title, url, published, text, scope="body") -> Source:
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text or len(text) > MAX_SOURCE_CHARS:
        raise ValueError("본문이 비어 있거나 입력 길이 한도를 초과했습니다.")
    return Source(id="", name=name, market=market, title=title, url=url,
                  published_at=published.astimezone(KST).isoformat(), content_scope=scope, text=text)


class WebReader:
    """로그인이나 인증 헤더 없이 고정된 공개 출처를 조회합니다."""

    def __init__(self):
        self.session = requests.Session()
        retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = f"{USER_AGENT}/1.0"
        self.robots = {}

    def html(self, url: str) -> str:
        for _ in range(4):
            parsed = urlsplit(url)
            if (parsed.scheme != "https" or parsed.hostname not in {"t.me", "www.kcif.or.kr"}
                    or parsed.username or parsed.password or parsed.port not in (None, 443)):
                raise ValueError("허용되지 않은 수집 주소입니다.")
            origin = f"{parsed.scheme}://{parsed.netloc}"
            if origin not in self.robots:
                response = self.session.get(f"{origin}/robots.txt", timeout=20, allow_redirects=False)
                policy = RobotFileParser()
                if response.status_code == 404:
                    policy.parse([])
                else:
                    response.raise_for_status()
                    policy.parse(response.text.splitlines())
                self.robots[origin] = policy
            policy = self.robots[origin]
            if not policy.can_fetch(USER_AGENT, url) or (policy.crawl_delay(USER_AGENT) or 0) > 1:
                raise ValueError("해당 출처의 robots 정책에 따라 수집하지 않습니다.")
            with self.session.get(url, timeout=20, allow_redirects=False, stream=True) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_content(65536):
                    body.extend(chunk)
                    if len(body) > 3_000_000:
                        raise ValueError("응답 크기가 3 MB를 초과했습니다.")
                return body.decode("utf-8", errors="replace")
        raise ValueError("리다이렉트 횟수를 초과했습니다.")

    def close(self):
        self.session.close()


def collect_telegram(reader: WebReader, channel: str, now: datetime) -> list[Source]:
    soup = BeautifulSoup(reader.html(f"https://t.me/s/{channel}"), "html.parser")
    posts = []
    for node in soup.select(".tgme_widget_message[data-post]"):
        body = node.select_one(".tgme_widget_message_text")
        stamp = node.select_one("time[datetime]")
        post_id = node.get("data-post", "")
        if not body or not stamp or not re.fullmatch(re.escape(channel) + r"/\d+", post_id):
            continue
        try:
            published = datetime.fromisoformat(stamp["datetime"].replace("Z", "+00:00"))
            if published.tzinfo is None or not fresh(published, now):
                continue
        except ValueError:
            continue
        text = body.get_text("\n", strip=True)
        if text:
            posts.append((published, text, f"https://t.me/{post_id}"))
    posts.sort(key=lambda item: item[0], reverse=True)
    result = []
    for market, keywords in TELEGRAM_CHANNELS[channel].items():
        for published, text, url in posts:
            if any(keyword in text for keyword in keywords):
                result.append(make_source(f"Telegram {channel}", market, text.splitlines()[0], url, published, text))
                break
    return result


def collect_kcif(reader: WebReader, now: datetime) -> list[Source]:
    soup = BeautifulSoup(reader.html(KCIF_URL), "html.parser")
    links = soup.select("#contents a[href*='/annual/reportView'][href*='mn=001002']")
    seen = set()
    for anchor in links[:6]:
        url = urljoin(KCIF_URL, anchor["href"])
        if url in seen:
            continue
        seen.add(url)
        detail = BeautifulSoup(reader.html(url), "html.parser")
        title = detail.select_one(".view_top > strong")
        stamp = detail.select_one(".view_top .date_bar")
        body = detail.select_one(".page_view .cont_area")
        if not all((title, stamp, body)):
            continue
        matched = re.search(r"(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})", stamp.get_text())
        if not matched:
            continue
        published = datetime(*map(int, matched.groups()), tzinfo=KST)
        if fresh(published, now):
            return [make_source("KCIF 국제금융속보", "global", title.get_text(strip=True), url,
                                published, body.get_text("\n", strip=True))]
    return []


def collect_naver(reader: WebReader, now: datetime) -> list[Source]:
    """새 네이버 증권 화면의 공개 목록 → 최신 장마감 글 → 상세 본문 수집."""
    def read_data(url, params=None):
        response = reader.session.get(url, params=params, timeout=20, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"네이버 리서치 HTTP {response.status_code}")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("네이버 리서치 응답 형식이 변경되었습니다.")
        return data

    keyword = re.sub(r"\s+", "", NAVER_KEYWORD)
    for page in range(5):
        listing = read_data(NAVER_DATA_URL, {"query": NAVER_KEYWORD, "index": page, "size": 20})
        if not isinstance(listing.get("items"), list):
            raise ValueError("네이버 리서치 목록 형식이 변경되었습니다.")
        items = sorted(listing["items"], key=lambda item: item.get("writeDate", ""), reverse=True)
        for item in items:
            nid = str(item.get("nid", ""))
            if not re.fullmatch(r"\d+", nid) or keyword not in re.sub(r"\s+", "", item.get("title", "")):
                continue
            try:
                published = datetime.strptime(item["writeDate"], "%Y-%m-%d").replace(tzinfo=KST)
            except (KeyError, ValueError, TypeError):
                continue
            if not fresh(published, now):
                continue
            detail = read_data(f"{NAVER_DATA_URL}/{nid}")
            if str(detail.get("nid")) != nid:
                raise ValueError("네이버 리서치 목록과 상세 글 ID가 일치하지 않습니다.")
            title = detail.get("title", "")
            if keyword not in re.sub(r"\s+", "", title):
                continue
            published = datetime.strptime(detail["writeDate"], "%Y-%m-%d").replace(tzinfo=KST)
            if not fresh(published, now):
                continue
            body = BeautifulSoup(detail.get("content", ""), "html.parser")
            for node in body.select("script, style"):
                node.decompose()
            text = body.get_text("\n", strip=True)
            if not text:
                continue
            return [make_source(f"네이버 리서치 · {detail.get('brokerName', '증권사')}",
                                "korea", title, f"{NAVER_RESEARCH_URL}/{nid}", published, text)]
        if not listing.get("hasNext"):
            break
    return []


def collect_sources() -> tuple[list[Source], list[str]]:
    now, sources, warnings = datetime.now(KST), [], []
    reader = WebReader()
    jobs = [(f"Telegram {channel}", lambda c=channel: collect_telegram(reader, c, now))
            for channel in TELEGRAM_CHANNELS]
    jobs += [("KCIF", lambda: collect_kcif(reader, now)), ("네이버", lambda: collect_naver(reader, now))]
    try:
        for name, job in jobs:
            try:
                items = job()
                sources.extend(items)
                if not items:
                    warnings.append(f"{name}: 기간 내 조건에 맞는 자료 없음")
                print(f"[수집] {name}: {len(items)}건", flush=True)
            except Exception as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                warnings.append(f"{name}: {reason}")
                print(f"[수집 제외] {name}: {reason}", flush=True)
    finally:
        reader.close()
    for index, source in enumerate(sources, 1):
        source.id = f"S{index:02d}"
    return sources, warnings


def paragraphs(result):
    if isinstance(result, Analysis):
        return result.points
    return result.summary + result.korea + result.global_market + result.risks


def report_style_issues(report):
    """자료 중계형 문체와 본문에 노출된 내부 ID를 재작성 대상으로 찾습니다."""
    text = "\n".join([report.title] + [p.text for p in paragraphs(report)])
    pattern = (
        r"(?:제공(?:된)?|입력|수집|해당|당일 시황|한(?:\s+분석)?|다른)\s*자료"
        r"|자료에\s*따르면|자료에(?:서)?\s*언급"
        r"|제시(?:됐|되었|되어)|(?:자료|보고서)(?:는|가|에서)\s*(?:평가|설명|전했|언급)"
        r"|(?<![A-Za-z0-9])S\d{2,}(?![A-Za-z0-9])"
    )
    return sorted(set(re.findall(pattern, text)))


def ask_model(client, model, role, payload, schema, sources):
    prompt = (ROOT / "prompts" / f"{role}.md").read_text(encoding="utf-8-sig")
    allowed = {source.id for source in sources}
    # GPT-6 계열은 추론 강도를 낮춰 일일 보고서의 처리 시간과 비용을 제한합니다.
    model_options = {"reasoning": {"effort": "low"}} if model.startswith("gpt-6") else {}
    for attempt in range(2):
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        print(f"[분석] {role} 시작", flush=True)
        response = client.responses.parse(model=model, input=messages, text_format=schema,
                                          max_output_tokens=10000, store=False, **model_options)
        result = response.output_parsed
        if response.status != "completed" or result is None:
            raise RuntimeError(f"{role}: 모델 응답이 완성되지 않았습니다.")
        invalid = [p.source_ids for p in paragraphs(result) if not p.source_ids or not set(p.source_ids) <= allowed]
        corrections = []
        if invalid:
            corrections.append(f"모든 문단은 실제 출처 ID {sorted(allowed)} 중 하나 이상을 참조해야 합니다. 잘못된 참조: {invalid}")
        if isinstance(result, Report):
            style_issues = report_style_issues(result)
            if style_issues:
                corrections.append(
                    f"본문에 자료 전달 표현 또는 내부 ID가 남았습니다: {style_issues}. "
                    "시장·기업·투자 주체를 주어로 하는 직접 작성한 시황 문장으로 다시 쓰세요. "
                    "단어만 삭제하지 말고 사실·수치·예정·의혹의 의미를 유지해 문장을 고치세요. "
                    "검증용 설명은 review_notes에만, ID는 source_ids에만 넣으세요."
                )
        if not corrections:
            return result
        payload = {**payload, "previous_output": result.model_dump(),
                   "correction": "\n".join(corrections)}
    raise RuntimeError(f"{role}: 수정 후에도 출처 또는 문체 검사를 통과하지 못했습니다.")


def report_text(text):
    """모델이 본문에 남긴 내부 출처 표기도 최종 저장 시 제거합니다."""
    return re.sub(r"\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]", "", text).strip()


def write_report(report, now, output_dir):
    # source_ids와 review_notes는 분석·검토 단계에서만 사용합니다.
    text = [report_text(report.title), f"작성 기준: {now:%Y-%m-%d %H:%M} KST", ""]
    for heading, items in [("핵심 요약", report.summary), ("국내시장", report.korea),
                           ("글로벌시장", report.global_market), ("시장 전망과 주요 변수", report.risks)]:
        text += [f"[{heading}]", ""]
        for item in items:
            text += [f"- {report_text(item.text)}", ""]
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{now:%Y-%m-%d}_report.txt"
    report_path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="실제 자료와 LLM API로 일일 시장 시황을 작성합니다.")
    parser.add_argument("--env", type=Path, help="별도 .env 경로")
    parser.add_argument("--model", help="사용할 OpenAI 모델")
    parser.add_argument("--collect-only", action="store_true", help="파일 저장 없이 수집 결과만 콘솔에서 확인")
    args = parser.parse_args()
    load_environment(args.env)
    if not args.collect_only and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY를 .env에 설정하세요.")
    try:
        sources, warnings = collect_sources()
        if args.collect_only:
            print(f"수집 완료: {len(sources)}건")
            for warning in warnings:
                print(f"[확인 사항] {warning}")
            return 0
        domestic = [s for s in sources if s.market == "korea"]
        overseas = [s for s in sources if s.market == "global"]
        if not domestic or not overseas:
            raise RuntimeError("국내와 글로벌 자료가 각각 한 건 이상 있어야 시황을 작성합니다.")
        model = args.model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        print(f"[모델] {model}", flush=True)
        now = datetime.now(KST)
        with OpenAI(timeout=90, max_retries=2) as client:
            korean = ask_model(client, model, "domestic", {"as_of": now.isoformat(), "sources": [s.model_dump() for s in domestic]}, Analysis, domestic)
            global_result = ask_model(client, model, "global", {"as_of": now.isoformat(), "sources": [s.model_dump() for s in overseas]}, Analysis, overseas)
            payload = {"as_of": now.isoformat(), "sources": [s.model_dump() for s in sources],
                       "domestic_analysis": korean.model_dump(), "global_analysis": global_result.model_dump(),
                       "collection_notes": warnings}
            draft = ask_model(client, model, "writer", payload, Report, sources)
            final = ask_model(client, model, "reviewer", {"as_of": now.isoformat(), "sources": payload["sources"],
                                                       "draft": draft.model_dump(), "collection_notes": warnings}, Report, sources)
        report_path = write_report(final, now, ROOT / "output")
        print(f"시황 작성 완료: {report_path}")
        return 0
    except Exception as exc:
        message = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        print(f"실행 중단: {message}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
