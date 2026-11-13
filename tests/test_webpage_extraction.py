"""Webpage text extraction tests: extract_main_text picks the article body, not the chrome.

The old rule took only <p> text whenever a page had any <p>. On sites that keep the article
in <div>s and use <p> only for the footer, the article never reached the model and the
check came back "cannot determine" (PROGRESS.md, 2026-10-11, a tccf.org.tw health article).
These tests pin the fallback order (<p> -> <article> -> <main> -> whole body), the title /
description prefix, and the removal of navigation and footer text.

    python3 tests/test_webpage_extraction.py      # standalone
    python3 -m pytest tests/ -v                    # with pytest installed
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.preprocessing_service import extract_main_text  # noqa: E402

_ARTICLE = "研究發現過量服用維他命B6會增加髖部骨折的風險。" * 10  # ~250 chars


def _page(body: str, head: str = "") -> str:
    return f"<html><head>{head}</head><body>{body}</body></html>"


def test_uses_paragraphs_when_they_hold_the_article():
    html = _page(f"<nav>首頁 新聞 關於</nav><div><p>{_ARTICLE}</p></div>")
    text = extract_main_text(html)
    assert _ARTICLE in text
    assert "首頁" not in text


def test_falls_back_to_div_body_when_paragraphs_are_only_the_footer():
    # The 2026-10-11 case: the article lives in a <div>, the only <p>s are contact lines.
    html = _page(
        f"<div class='content'>{_ARTICLE}</div>"
        "<p>加入我們的粉絲團</p><p>地址：臺北市石牌路二段95號</p>"
    )
    text = extract_main_text(html)
    assert _ARTICLE in text


def test_prefers_article_element_over_whole_body():
    html = _page(
        "<div>熱門文章 A</div><div>熱門文章 B</div>"
        f"<article>{_ARTICLE}</article>"
        "<p>短短的頁尾</p>"
    )
    text = extract_main_text(html)
    assert _ARTICLE in text
    assert "熱門文章" not in text


def test_prefers_main_element_when_there_is_no_article():
    html = _page(f"<div>側邊選單</div><main>{_ARTICLE}</main>")
    text = extract_main_text(html)
    assert _ARTICLE in text
    assert "側邊選單" not in text


def test_strips_navigation_footer_scripts_and_styles():
    html = _page(
        "<nav>選單項目</nav>"
        "<script>var tracking = 1;</script><style>.x{color:red}</style>"
        f"<div>{_ARTICLE}</div>"
        "<footer>版權所有</footer>"
    )
    text = extract_main_text(html)
    assert _ARTICLE in text
    for noise in ("選單項目", "tracking", "color:red", "版權所有"):
        assert noise not in text, noise


def test_prefixes_title_and_description():
    head = (
        "<title>喝熱檸檬水能防癌？</title>"
        "<meta property='og:description' content='查核：沒有證據支持熱檸檬水能防癌。'>"
    )
    text = extract_main_text(_page(f"<div>{_ARTICLE}</div>", head))
    lines = text.splitlines()
    assert lines[0] == "喝熱檸檬水能防癌？"
    assert lines[1] == "查核：沒有證據支持熱檸檬水能防癌。"
    assert _ARTICLE in text


def test_skips_description_already_in_body():
    head = f"<meta name='description' content='{_ARTICLE[:30]}'>"
    text = extract_main_text(_page(f"<p>{_ARTICLE}</p>", head))
    assert text == _ARTICLE


def test_short_page_returns_longest_candidate():
    html = _page("<div>只有一句話的公告，內容不到兩百字。</div><p>頁尾</p>")
    text = extract_main_text(html)
    assert "只有一句話的公告" in text


def test_empty_page_returns_empty_string():
    assert extract_main_text("<html><body></body></html>") == ""


async def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            if asyncio.iscoroutinefunction(test):
                await test()
            else:
                test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {test.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {test.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
