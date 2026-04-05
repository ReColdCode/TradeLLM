import os
import re
import time
import string
import random
import logging
import html2text

from urllib.parse import urlparse
import requests


def generate_filename():
    """生成18位数字和字母组成的文件名"""
    return ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(18))


def sanitize_filename(name, ascii=False):
    """整理文件名，移除非法字符"""
    if not name or not name.strip():
        return generate_filename()
    # 移除非法文件名字符
    name = re.sub(r'[<>:"/\\|?*]', '', name)
    if ascii:  # 移除非ASCII字符
        name = re.sub(r'[^\x00-\x7F]', '', name)
    if not name.strip():
        return generate_filename()
    return name[:50]  # 限制文件名长度


def url_type_analyse(url, timeout=5):
    """
    用来检查url的类型
    :return:文件、网页、None
    """
    parsed_url = urlparse(url)
    path = parsed_url.path
    ext = os.path.splitext(path)[1].lower()
    file_exts = ['.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
                 '.zip', '.rar', '.7z', '.txt', '.csv']
    web_exts = ['.html', '.htm', '.shtml', '.php', '.asp', '.aspx', '.jsp']
    if ext in file_exts:
        return "文件"
    elif ext in web_exts:
        return "网页"
    else:
        try:
            response = requests.head(url, timeout=timeout, allow_redirects=True)
            content_type = response.headers.get('content-type', '').lower()
            if 'text/html' in content_type:
                return "网页"
            elif any(file_type in content_type for file_type in
                     ['application/pdf', 'application/msword', 'application/vnd.ms-excel',
                      'application/zip', 'application/octet-stream']):
                return "文件"
            else:
                logging.log(logging.WARNING, f'无法确定{url}的类型')
                return None
        except requests.RequestException:
            logging.log(logging.ERROR, f'无法确定{url}的类型')
            return None


def human_like_delay(min_seconds: float, max_seconds: float, verbose: bool = False):
    """模拟人类操作的随机延迟"""
    delay = random.uniform(min_seconds, max_seconds)
    if verbose:
        print(f"......模拟人类点击时间:{delay:.1f}秒......")
    time.sleep(delay)


def html2txt(html, path):
    """使用html2text库转换HTML为纯文本并保存到指定路径"""
    try:
        h = html2text.HTML2Text()
        h.ignore_links = True
        h.ignore_images = True
        h.ignore_tables = False
        h.body_width = 0
        text_content = h.handle(html)

        output_dir = os.path.dirname(path)
        os.makedirs(output_dir, exist_ok=True)

        with open(path, 'w', encoding='utf-8') as f:
            f.write(text_content)
        return True

    except Exception as e:
        logging.log(logging.WARNING, f"保存网页内容到{path}失败:{e}")
        return False
