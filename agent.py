import html
import os
import re
import smtplib
import ssl
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Optional

import feedparser
import requests
from dotenv import load_dotenv

load_dotenv()

RSS_FEEDS = {
    "TechCrunch AI": "https://techcrunch.com/category/artificial-intelligence/feed/",
    "Hacker News": "https://hnrss.org/frontpage",
    "arXiv AI": "https://rss.arxiv.org/rss/cs.AI",
}


@dataclass
class NewsItem:
    """تمثيل خبر واحد مع الملخص والصورة والرابط."""

    source: str
    title: str
    link: str
    summary: str
    image_url: Optional[str] = None


def clean_text(raw: str, max_len: int = 420) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    # إزالة سطور Points / Comments / Article URL الخام إن وجدت في بعض خلاصات RSS
    text = re.sub(r"(Article URL|Comments URL|Points:\s*\d+|#\s*Comments:\s*\d+).*", "", text)
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    if len(text) > max_len:
        return text[:max_len].rsplit(" ", 1)[0] + "..."
    return text


def extract_image_url(entry) -> Optional[str]:
    """استخراج رابط الصورة من بيانات RSS إن وجد."""
    media_content = getattr(entry, "media_content", None)
    if media_content and isinstance(media_content, list):
        for media in media_content:
            url = media.get("url", "")
            if url.startswith(("https://", "http://")):
                return url

    media_thumb = getattr(entry, "media_thumbnail", None)
    if media_thumb and isinstance(media_thumb, list):
        url = media_thumb[0].get("url", "")
        if url.startswith(("https://", "http://")):
            return url

    enclosures = getattr(entry, "enclosures", None)
    if enclosures and isinstance(enclosures, list):
        for enc in enclosures:
            if str(enc.get("type", "")).startswith("image/"):
                url = enc.get("href") or enc.get("url", "")
                if url.startswith(("https://", "http://")):
                    return url

    if getattr(entry, "content", None):
        content_html = entry.content[0].get("value", "")
    else:
        content_html = getattr(entry, "summary", "") or getattr(entry, "description", "")

    match = re.search(
        r'<img[^>]+src=["\'](https?://[^"\']+)["\']', content_html, re.IGNORECASE
    )
    if match:
        return match.group(1)

    return None


def fetch_news(max_per_feed: int = 5) -> List[NewsItem]:
    items: List[NewsItem] = []
    for source, url in RSS_FEEDS.items():
        parsed = feedparser.parse(url)
        for entry in parsed.entries[:max_per_feed]:
            title = clean_text(getattr(entry, "title", "بدون عنوان"), max_len=160)
            link = getattr(entry, "link", "").strip()
            raw_summary = (
                getattr(entry, "summary", "")
                or getattr(entry, "description", "")
                or ""
            )
            summary = clean_text(raw_summary, max_len=420)
            image_url = extract_image_url(entry)

            if link.startswith(("https://", "http://")):
                items.append(
                    NewsItem(
                        source=source,
                        title=title,
                        link=link,
                        summary=summary
                        or "ملخص مختصر غير متاح في المصدر؛ افتح المقال لقراءة التفاصيل.",
                        image_url=image_url,
                    )
                )
    return items


def summarize_with_hf(items: List[NewsItem]) -> str:
    """توليد ملخص تنفيذي بالعربية عبر Hugging Face (اختياري عند توفر التوكن)."""
    token = os.getenv("HF_API_TOKEN", "").strip()
    model = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()

    if not token:
        return ""

    bullet_lines = "\n".join(
        f"- [{it.source}] {it.title}: {it.summary}" for it in items[:10]
    )
    prompt = (
        "أنت محرر أخبار تقنية. اكتب ملخصاً تنفيذياً باللغة العربية لأهم 5 أخبار "
        "من القائمة التالية، في نقاط قصيرة وواضحة ومفيدة لمهندسي الذكاء الاصطناعي:\n\n"
        f"{bullet_lines}"
    )

    endpoint = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 700,
            "temperature": 0.3,
            "return_full_text": False,
        },
    }

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=40)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0].get("generated_text", "").strip()
    except requests.RequestException:
        return ""
    return ""


def build_email_body(items: List[NewsItem], ai_summary: str) -> tuple[str, str]:
    safe_ai = html.escape(ai_summary).replace("\n", "<br>") if ai_summary else ""

    ai_section_html = ""
    if safe_ai:
        ai_section_html = f"""
        <div dir="rtl" style="background:#eff6ff; border-right:4px solid #2563eb; padding:14px 16px; border-radius:8px; margin-bottom:20px; text-align:right;">
          <h3 style="margin:0 0 8px 0; color:#1e3a8a; font-size:16px;">ملخص الذكاء الاصطناعي (أبرز النقاط)</h3>
          <p style="margin:0; line-height:1.8; color:#1f2937; font-size:14px;">{safe_ai}</p>
        </div>
        """

    cards_html = []
    rows_text = []

    for idx, it in enumerate(items, start=1):
        t = html.escape(it.title)
        s = html.escape(it.source)
        u = html.escape(it.link)
        desc = html.escape(it.summary)

        img_html = ""
        if it.image_url:
            img_u = html.escape(it.image_url)
            img_html = (
                f'<img src="{img_u}" alt="{t}" '
                f'style="width:100%; max-height:240px; object-fit:cover; border-radius:8px; margin:10px 0 12px 0; display:block;">'
            )

        # بطاقة مستقلة بـ LTR للعناوين والملخصات الإنجليزية لمنع تداخل العلامات
        cards_html.append(
            f"""
            <div dir="ltr" style="background:#ffffff; border:1px solid #e5e7eb; border-radius:12px; padding:16px; margin-bottom:16px; text-align:left; box-shadow:0 1px 2px rgba(0,0,0,0.04);">
              <span style="display:inline-block; background:#eef2ff; color:#3730a3; font-size:12px; font-weight:600; padding:3px 10px; border-radius:999px;">#{idx} · {s}</span>
              <h3 style="margin:10px 0 6px 0; font-size:17px; color:#111827; line-height:1.4;">{t}</h3>
              {img_html}
              <p style="margin:0 0 14px 0; font-size:14px; color:#374151; line-height:1.7;">
                <strong style="color:#111827;">Summary:</strong> {desc}
              </p>
              <a href="{u}" style="display:inline-block; background:#111827; color:#ffffff; text-decoration:none; font-size:13px; font-weight:600; padding:8px 14px; border-radius:8px;">Read Full Article →</a>
            </div>
            """
        )

        rows_text.append(
            f"{idx}. [{it.source}] {it.title}\n"
            f"   Summary: {it.summary}\n"
            f"   Link: {it.link}\n"
        )

    html_body = f"""
    <html>
      <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif; background:#f3f4f6; padding:24px 12px; margin:0;">
        <div style="max-width:680px; margin:0 auto;">
          <div dir="rtl" style="margin-bottom:16px; text-align:right;">
            <h2 style="margin:0; color:#111827; font-size:22px;">نشرة الذكاء الاصطناعي والبرمجة اليومية</h2>
            <p style="margin:4px 0 0 0; color:#6b7280; font-size:13px;">ملخصات مختارة مع الصور ورابط المقال الكامل</p>
          </div>
          {ai_section_html}
          {''.join(cards_html)}
          <p dir="rtl" style="font-size:12px; color:#6b7280; text-align:center; margin-top:20px;">
            تم الإرسال تلقائياً بواسطة AI &amp; Dev Digest Agent
          </p>
        </div>
      </body>
    </html>
    """

    ai_section_text = (
        f"ملخص الذكاء الاصطناعي:\n{ai_summary}\n{'-' * 40}\n" if ai_summary else ""
    )
    text_body = (
        "نشرة الذكاء الاصطناعي والبرمجة اليومية\n"
        f"{'=' * 40}\n"
        f"{ai_section_text}"
        + "\n".join(rows_text)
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