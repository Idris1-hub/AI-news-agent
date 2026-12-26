import html
import os
import re
import smtplib
import ssl
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List
import feedparser
import requests
from dotenv import load_dotenv

load_dotenv()

RSS_FEEDS = {
    "Hacker News": "https://hnrss.org/frontpage",
    "arXiv AI": "https://rss.arxiv.org/rss/cs.AI",
    "TechCrunch AI": "https://techcrunch.com/category/artificial-intelligence/feed/",
}


@dataclass
class NewsItem:
    source: str
    title: str
    link: str
    summary: str


def clean_text(raw: str, max_len: int = 280) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return text[:max_len] + ("..." if len(text) > max_len else "")


def fetch_news(max_per_feed: int = 5) -> List[NewsItem]:
    items: List[NewsItem] = []
    for source, url in RSS_FEEDS.items():
        parsed = feedparser.parse(url)
        for entry in parsed.entries[:max_per_feed]:
            title = clean_text(getattr(entry, "title", "بدون عنوان"), max_len=160)
            link = getattr(entry, "link", "").strip()
            raw_summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
            summary = clean_text(raw_summary, max_len=300)
            if link.startswith(("https://", "http://")):
                items.append(NewsItem(source=source, title=title, link=link, summary=summary))
    return items


def summarize_with_hf(items: List[NewsItem]) -> str:
    token = os.getenv("HF_API_TOKEN", "").strip()
    model = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()

    if not token:
        return ""

    bullet_lines = "\n".join(
        f"- [{it.source}] {it.title} | {it.summary} | {it.link}" for it in items[:12]
    )
    prompt = (
        "أنت مساعد تقني. لخص أهم أخبار الذكاء الاصطناعي والبرمجة التالية باللغة العربية "
        "في نقاط مختصرة وواضحة مع الإبقاء على الروابط:\n\n"
        f"{bullet_lines}"
    )

    endpoint = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 700, "temperature": 0.3, "return_full_text": False},
    }

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0].get("generated_text", "").strip()
    except requests.RequestException:
        return ""
    return ""


def build_email_body(items: List[NewsItem], ai_summary: str) -> tuple[str, str]:
    safe_ai = html.escape(ai_summary).replace("\n", "<br>") if ai_summary else ""

    rows_html = []
    rows_text = []
    for it in items:
        t = html.escape(it.title)
        s = html.escape(it.source)
        u = html.escape(it.link)
        rows_html.append(
            f"<li><strong>[{s}]</strong> <a href=\"{u}\">{t}</a><br><small>{html.escape(it.summary)}</small></li>"
        )
        rows_text.append(f"- [{it.source}] {it.title}\n  {it.link}")

    ai_section_html = (
        f"<h3>ملخص الذكاء الاصطناعي</h3><p>{safe_ai}</p><hr>" if safe_ai else ""
    )
    ai_section_text = (
        f"ملخص الذكاء الاصطناعي:\n{ai_summary}\n{'-' * 40}\n" if ai_summary else ""
    )

    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; direction: rtl; text-align: right;">
        <h2>نشرة الذكاء الاصطناعي والبرمجة اليومية</h2>
        {ai_section_html}
        <h3>أحدث العناوين</h3>
        <ul>{''.join(rows_html)}</ul>
      </body>
    </html>
    """
    text_body = (
        "نشرة الذكاء الاصطناعي والبرمجة اليومية\n"
        f"{'=' * 40}\n"
        f"{ai_section_text}"
        "أحدث العناوين:\n" + "\n".join(rows_text)
    )
    return text_body, html_body


def send_email(subject: str, text_body: str, html_body: str) -> None:
    host = os.environ["SMTP_HOST"]
    port = int(os.getenv("SMTP_PORT", "587"))
    sender = os.environ["SENDER_EMAIL"]
    password = os.environ["SENDER_APP_PASSWORD"]
    recipient = os.environ["RECIPIENT_EMAIL"]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient

    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    context = ssl.create_default_context()
    with smtplib.SMTP(host, port, timeout=20) as server:
        server.starttls(context=context)
        server.login(sender, password)
        server.sendmail(sender, [recipient], msg.as_string())


def main() -> None:
    max_per_feed = int(os.getenv("MAX_ITEMS_PER_FEED", "5"))
    items = fetch_news(max_per_feed=max_per_feed)
    if not items:
        raise RuntimeError("لم يتم جلب أي أخبار من خلاصات RSS.")

    ai_summary = summarize_with_hf(items)
    text_body, html_body = build_email_body(items, ai_summary)
    send_email(
        subject="نشرة الذكاء الاصطناعي والبرمجة اليومية",
        text_body=text_body,
        html_body=html_body,
    )
    print(f"تم إرسال النشرة بنجاح ({len(items)} خبر).")


if __name__ == "__main__":
    main()