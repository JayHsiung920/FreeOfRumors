import asyncio
import re
import base64
import httpx
import logging
import os
import yt_dlp
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# ==========================================
# 🟢 一次組任務：URL 處理與網頁抓取
# ==========================================

def clean_url(url: str) -> str:
    """
    清除網址中的追蹤參數 (例如 fbclid, utm_source)，保持網址乾淨。
    """
    # 這裡用簡單的字串切割，把 ? 之後常見的廣告追蹤碼拿掉
    if "?" in url:
        base_url, params = url.split("?", 1)
        # 如果你只想保留乾淨的 base_url，或者可以針對特定參數過濾
        # 目前先簡單粗暴地去除所有參數，實務上可依需求調整
        if "fbclid=" in params or "utm_" in params:
            return base_url
    return url

def extract_urls(text: str) -> list[str]:
    """
    從字串中萃取網址，並進行初步的淨化。
    """
    if not text:
        return []
        
    url_pattern = re.compile(r'https?://\S+')
    raw_urls = url_pattern.findall(text)
    
    # 清除追蹤碼
    clean_urls = [clean_url(u) for u in raw_urls]
    return clean_urls

# Body text shorter than this is treated as "not the article" (e.g. only footer <p>s),
# and extraction falls back to a wider container.
_MIN_BODY_CHARS = 200

# Page chrome that never carries the article body.
_NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "aside", "form"]


def _normalize_lines(text: str) -> str:
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _pick_body_text(soup: BeautifulSoup) -> str:
    """Return the first candidate long enough to be the article body, narrowest first.

    Many sites keep the article in <div>s and use <p> only for the footer, so taking
    <p> text whenever any <p> exists can miss the article entirely.
    """
    paragraphs = [p.get_text().strip() for p in soup.find_all("p")]
    candidates = ["\n".join(p for p in paragraphs if p)]
    for name in ("article", "main"):
        node = soup.find(name)
        if node:
            candidates.append(_normalize_lines(node.get_text(separator="\n")))
    candidates.append(_normalize_lines((soup.body or soup).get_text(separator="\n")))

    for text in candidates:
        if len(text) >= _MIN_BODY_CHARS:
            return text
    return max(candidates, key=len)


def extract_main_text(html: str) -> str:
    """Extract title, description and body text from a page, joined by newlines."""
    soup = BeautifulSoup(html, "html.parser")

    title = soup.title.get_text(strip=True) if soup.title else ""
    meta = soup.find("meta", attrs={"property": "og:description"}) or soup.find(
        "meta", attrs={"name": "description"}
    )
    description = (meta.get("content") or "").strip() if meta else ""

    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    body = _pick_body_text(soup)

    # og:description is usually the article's first lines; skip it when the body has it.
    if description and description in body:
        description = ""
    return "\n".join(part for part in (title, description, body) if part)


async def fetch_webpage_text(url: str) -> str:
    """
    自動連線到該網址，抓取裡面的純文字新聞/文章內容。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    cookies = {"over18": "1"}
    
    try:
        # 🌟 新增 verify=False 來忽略 SSL 憑證錯誤 🌟
        async with httpx.AsyncClient(headers=headers, cookies=cookies, follow_redirects=True, verify=False, timeout=10.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            return extract_main_text(response.text)
    except Exception as e:
        logger.error(f"抓取網頁 {url} 失敗: {e}")
        return f"無法讀取此網頁內容 (錯誤: {e})"

async def fetch_yt_shorts_audio(url: str) -> dict:
    """
    下載 YouTube Shorts 影片的音訊，並回傳可用於 Gemini 的格式。
    考量到速度與檔案大小，優先抓取「純音訊」。
    """
    def _download_task():
        # 設定 yt-dlp 參數：只抓取音訊，格式設為 m4a
        ydl_opts = {
            'format': 'm4a/bestaudio/best',
            'outtmpl': 'temp_shorts.%(ext)s', # 暫存檔名
            'quiet': True,                    # 不要在終端機印出一大堆下載進度
            'no_warnings': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # 提取資訊並下載
            info = ydl.extract_info(url, download=True)
            # 取得實際儲存的檔名
            filename = ydl.prepare_filename(info)
            return filename

    try:
        # 使用 asyncio.to_thread 讓下載在背景執行，避免卡死整個伺服器
        filename = await asyncio.to_thread(_download_task)

        # 讀取下載好的音檔變成 bytes
        with open(filename, "rb") as f:
            file_bytes = f.read()

        # 用完即丟！刪除暫存檔，保持主機乾淨
        os.remove(filename)

        # 回傳 bytes 與對應的 MIME type (m4a 對應 audio/mp4)
        return {
            "file_bytes": file_bytes,
            "mime_type": "audio/mp4"
        }
    except Exception as e:
        logger.error(f"下載 Shorts {url} 失敗: {e}")
        return None

async def fetch_tiktok_video(url: str) -> dict:
    """
    透過第三方免費 API (TikWM) 繞過防護，直接取得 TikTok 無浮水印影片。
    """
    api_url = "https://www.tikwm.com/api/"
    
    try:
        # 設定較長的 timeout，因為有時候 API 處理影片需要一點時間
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            # 步驟 1：把網址丟給 API 詢問真實的影片載點
            # 這裡使用 POST 請求，並帶上你要查詢的網址
            api_response = await client.post(api_url, data={"url": url, "hd": 1})
            api_response.raise_for_status()
            data = api_response.json()
            
            # API 回傳 code 為 0 代表成功解析
            if data.get("code") == 0:
                # 抓出沒有浮水印的真實 mp4 影片網址
                video_play_url = data["data"]["play"]
                
                # 步驟 2：直接去這個乾淨的網址把 mp4 檔案載下來
                video_response = await client.get(video_play_url)
                video_response.raise_for_status()
                
                return {
                    "file_bytes": video_response.content,
                    "mime_type": "video/mp4"
                }
            else:
                logger.error(f"TikTok API 解析失敗，錯誤訊息: {data.get('msg')}")
                return None
                
    except Exception as e:
        logger.error(f"下載 TikTok {url} 發生例外錯誤: {e}")
        return None

async def fetch_trending_rumors() -> str:
    """
    爬取台灣事實查核中心最新一週的謠言 TOP 10，回傳格式化文字供 LINE 回覆使用。
    每次呼叫都即時爬取，自動取得當週最新內容。
    """
    category_url = "https://tfc-taiwan.org.tw/category/weekly-top-ten-rumors/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=15.0) as client:
            # 取分類頁，找最新文章連結
            resp = await client.get(category_url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            article_url = None
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "/top10_" in href:
                    article_url = href if href.startswith("http") else f"https://tfc-taiwan.org.tw{href}"
                    break

            if not article_url:
                return "⚠️ 目前無法取得謠言趨勢，請稍後再試。"

            # 取文章頁面
            resp2 = await client.get(article_url)
            resp2.raise_for_status()
            soup2 = BeautifulSoup(resp2.text, "html.parser")

            # 取標題（含日期範圍）
            title_tag = soup2.find("h1")
            title = title_tag.get_text(strip=True) if title_tag else "本週謠言 TOP 10"

            # 謠言連結以 ❌ 或 ⚠️ 開頭
            rumors = []
            seen = set()
            for a in soup2.find_all("a", href=True):
                text = a.get_text(strip=True)
                if ("❌" in text or "⚠️" in text) and text not in seen:
                    rumors.append(text)
                    seen.add(text)

            if not rumors:
                return f"📊 {title}\n\n目前無法解析謠言列表，請直接查看：\n{article_url}"

            lines = [f"📊 {title}", ""]
            for i, rumor in enumerate(rumors[:10], 1):
                lines.append(f"{i}. {rumor}")
            lines += ["", f"📌 資料來源：台灣事實查核中心", article_url]
            return "\n".join(lines)

    except Exception as e:
        logger.error(f"fetch_trending_rumors 失敗: {e}")
        return "⚠️ 目前無法取得謠言趨勢，請稍後再試。"


async def fetch_facebook_video(url: str) -> dict:
    """
    嘗試下載公開的 Facebook 影片 (Reels / Watch)。
    注意：FB 防護極嚴，僅能下載設定為「完全公開🌍」的影片，私人社團必定失敗。
    """
    def _download_task():
        ydl_opts = {
            # FB 影片格式較雜，讓 yt-dlp 自動挑選最好的 mp4
            'format': 'best[ext=mp4]/best', 
            'outtmpl': 'temp_fb.%(ext)s',
            'quiet': True,
            'no_warnings': True,
            # 基礎偽裝，減少被擋的機率
            'http_headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            }
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # 讓 yt-dlp 執行下載
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            return filename

    try:
        # 背景執行下載避免卡死
        filename = await asyncio.to_thread(_download_task)
        
        # 讀取下載好的影片
        with open(filename, "rb") as f:
            file_bytes = f.read()
            
        # 保持主機乾淨，用完即丟
        os.remove(filename)
        
        return {
            "file_bytes": file_bytes,
            "mime_type": "video/mp4"
        }
    except Exception as e:
        logger.error(f"下載 Facebook 影片 {url} 失敗: {e}")
        return None

async def fetch_ig_reel(url: str) -> dict:
    """
    嘗試下載 Instagram Reel 影片。
    注意：IG 防護極嚴，常強制要求登入 (Login required)。
    """
    def _download_task():
        ydl_opts = {
            'format': 'best[ext=mp4]/best', 
            'outtmpl': 'temp_ig.%(ext)s',
            'quiet': True,
            'no_warnings': True,
            'http_headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            }
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            return filename

    try:
        # 背景執行下載
        filename = await asyncio.to_thread(_download_task)
        
        # 讀取下載好的影片
        with open(filename, "rb") as f:
            file_bytes = f.read()
            
        # 保持主機乾淨，用完即丟
        os.remove(filename)
        
        return {
            "file_bytes": file_bytes,
            "mime_type": "video/mp4"
        }
    except Exception as e:
        logger.error(f"下載 IG Reel {url} 失敗: {e}")
        return None

# ==========================================
# 🟡 兩次組任務：多媒體檔案轉譯 (交給後端 B 呼叫 Gemini)
# ==========================================

def prepare_media_for_gemini(file_bytes: bytes, mime_type: str) -> dict:
    """
    將 LINE Bot 傳來的圖片/語音/影片 bytes 轉成 Base64。
    負責 LLM 的隊友可以直接把這個 dict 丟給 Gemini API。
    """
    encoded_string = base64.b64encode(file_bytes).decode('utf-8')
    return {
        "mime_type": mime_type, # 例如 "image/jpeg" 或 "audio/m4a" 或 "video/mp4"
        "data": encoded_string
    }

async def process_media_url(url: str) -> dict:
    """
    自動分發中心 (Router)：
    根據網址特徵，自動指派對應的武器。
    前端只要無腦呼叫這個函式，就能拿到準備好丟給 Gemini 的資料！
    """
    print(f"🕵️ 正在分析網址來源: {url}")
    
    # 1. YouTube Shorts (轉成音訊 Base64)
    if "youtube.com/shorts" in url or "youtu.be" in url:
        print("👉 判定為 YouTube Shorts，啟動純音訊提取...")
        result = await fetch_yt_shorts_audio(url)
        if result:
            return prepare_media_for_gemini(result["file_bytes"], result["mime_type"])
            
    # 2. TikTok (轉成影片 Base64)
    elif "tiktok.com" in url:
        print("👉 判定為 TikTok，啟動 API 突襲法...")
        result = await fetch_tiktok_video(url)
        if result:
            return prepare_media_for_gemini(result["file_bytes"], result["mime_type"])
            
    # 3. Facebook (轉成影片 Base64)
    elif "facebook.com" in url or "fb.watch" in url:
        print("👉 判定為 Facebook，嘗試下載公開影片...")
        result = await fetch_facebook_video(url)
        if result:
            return prepare_media_for_gemini(result["file_bytes"], result["mime_type"])
            
    # 4. Instagram Reels (轉成影片 Base64)
    elif "instagram.com/reel" in url or "instagram.com/p" in url:
        print("👉 判定為 Instagram，嘗試下載 Reel...")
        result = await fetch_ig_reel(url)
        if result:
            return prepare_media_for_gemini(result["file_bytes"], result["mime_type"])
            
    # 5. 一般新聞網頁 (回傳純文字)
    else:
        print("👉 判定為一般網頁，啟動文字爬蟲...")
        text_result = await fetch_webpage_text(url)
        # 為了跟影音 Base64 區分，我們把它包在 dict 裡，加上 text 標籤
        return {"type": "text", "data": text_result}
        
    # 如果抓取失敗，統一回傳 None
    return None
# ======== 這裡是你專屬的獨立測試區塊 ========
if __name__ == "__main__":
    import asyncio
    
    print("=== 開始測試 preprocessing_service ===")
    
    # 測試 1: URL 萃取與追蹤碼清除
    test_text = "這篇新聞太誇張了吧！快看 https://example.com/news?fbclid=IwAR2... 還有這個"
    urls = extract_urls(test_text)
    print(f"\n[測試 1] 抓到且淨化的網址: {urls}")
    
    # 測試 2: 新聞網站批量抓取測試
    print("\n[測試 2] 準備進行新聞網站抓取測試")
    
    # 請把這裡換成你剛剛去各大新聞網找的「最新文章網址」
    news_urls = [
        "https://news.pts.org.tw/article/810785",  # 替換成公視新聞網址
        "https://sports.ettoday.net/news/3175111", # 替換成 ETtoday 網址
        "https://news.ltn.com.tw/news/life/breakingnews/5455490" # 替換成自由時報網址
    ]
    
    for url in news_urls:
        print(f"\n▶ 正在測試: {url}")
        content = asyncio.run(fetch_webpage_text(url))
        
        # 只印出前 150 個字，避免終端機被洗版
        print(f"抓取結果 (前 150 字):\n{content[:150]}...")
        print("-" * 40)

    # 測試 3: 多媒體檔案轉 Base64
    print("\n[測試 3] 準備測試圖片轉 Base64")
    try:
        # 讀取剛剛放在專案根目錄的 test.jpg
        with open("test.jpg", "rb") as image_file:
            image_bytes = image_file.read()
            
        # 呼叫你寫好的轉換函式
        result = prepare_media_for_gemini(image_bytes, "image/jpeg")
        
        print(f"轉換成功！MIME 類型: {result['mime_type']}")
        # Base64 字串會非常長，我們只印出前 50 個字元來確認有沒有成功
        print(f"Base64 編碼前 50 個字元: {result['data'][:50]}...")
        print(f"總字串長度: {len(result['data'])} 字元")
        
    except FileNotFoundError:
        print("找不到 test.jpg，請確認你有放一張圖片在專案目錄（跟 main.py 同層）中喔！")

    # 測試 4: YouTube Shorts 音訊提取測試
    print("\n[測試 4] 準備測試 YouTube Shorts 下載")
    # 隨便找一個 YT Shorts 的短網址
    shorts_url = "https://youtube.com/shorts/GPXbHVrzC_0?si=2SPA7prghTODBwJ9" # <-- 請換成真實的 Shorts 網址！
    
    print(f"▶ 正在嘗試下載並提取音訊: {shorts_url}")
    # 執行我們剛寫好的函式
    shorts_result = asyncio.run(fetch_yt_shorts_audio(shorts_url))
    
    if shorts_result:
        print("✅ 下載成功！")
        # 把抓下來的音檔 bytes 直接丟進你寫好的 Base64 轉換器！
        base64_media = prepare_media_for_gemini(
            shorts_result["file_bytes"], 
            shorts_result["mime_type"]
        )
        print(f"MIME 類型: {base64_media['mime_type']}")
        print(f"Base64 前 50 個字元: {base64_media['data'][:50]}...")
    else:
        print("❌ 下載失敗！")

    # 測試 5: TikTok 影片下載測試
    print("\n[測試 5] 準備測試 TikTok 下載")
    # 隨便找一個 TikTok 影片網址 (通常是 https://vt.tiktok.com/... 或 https://www.tiktok.com/...)
    tiktok_url = "https://www.tiktok.com/@sunny776/video/7642382550668922120?is_from_webapp=1&sender_device=pc" # <-- 請換成真實的 TikTok 網址！
    
    print(f"▶ 正在嘗試下載影片: {tiktok_url}")
    tiktok_result = asyncio.run(fetch_tiktok_video(tiktok_url))
    
    if tiktok_result:
        print("✅ TikTok 下載成功！")
        tiktok_base64 = prepare_media_for_gemini(
            tiktok_result["file_bytes"], 
            tiktok_result["mime_type"]
        )
        print(f"MIME 類型: {tiktok_base64['mime_type']}")
        print(f"總字串長度: {len(tiktok_base64['data'])} 字元")
    else:
        print("❌ TikTok 下載失敗！(可能遇到了無情擋修)")

    # 測試 6: Facebook 影片下載測試
    print("\n[測試 6] 準備測試 Facebook 影片下載")
    # 請去 FB 隨便找一個「公開🌍」的 Reels 或影片網址
    # 格式通常是 https://www.facebook.com/watch/?v=... 或 https://www.facebook.com/reel/...
    fb_url = "https://www.facebook.com/share/r/1FfRJXShsq/" # <-- 請換成真實的 FB 網址！
    
    print(f"▶ 正在嘗試下載影片: {fb_url}")
    fb_result = asyncio.run(fetch_facebook_video(fb_url))
    
    if fb_result:
        print("✅ FB 下載成功！")
        fb_base64 = prepare_media_for_gemini(
            fb_result["file_bytes"], 
            fb_result["mime_type"]
        )
        print(f"MIME 類型: {fb_base64['mime_type']}")
        print(f"總字串長度: {len(fb_base64['data'])} 字元")
    else:
        print("❌ FB 下載失敗！(可能是私人影片或遇到強烈防護)")

    # 測試 7: 自動分發中心 (Router) 測試
    print("\n[測試 7] 準備測試自動分發中心 (Router)")
    
    # 你可以隨意替換這些網址來測試！
    test_urls = [
        "https://news.ebc.net.tw/news/society/554696", # 測試一般網頁
        "https://www.instagram.com/reel/DZECi_XMcGW/?utm_source=ig_web_copy_link&igsh=NTc4MTIwNjQ2YQ==" # <-- 請換成真實的 IG Reel 網址！
    ]
    
    for test_url in test_urls:
        print("-" * 40)
        final_result = asyncio.run(process_media_url(test_url))
        
        if final_result:
            if final_result.get("type") == "text":
                print(f"✅ 成功抓取網頁文字！(長度: {len(final_result['data'])} 字)")
            else:
                print(f"✅ 成功下載並轉換為 Base64！")
                print(f"MIME 類型: {final_result.get('mime_type')}")
                print(f"Base64 前 50 個字元: {final_result.get('data')[:50]}...")
        else:
            print("❌ 處理失敗，請使用者提供截圖或錄影。")
