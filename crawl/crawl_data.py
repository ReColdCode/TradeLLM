import os
import random
import logging
from urllib.parse import (
    urljoin,
    urlparse,
)

from DrissionPage import (
    ChromiumPage,
    SessionPage,
)

from utils import (
    sanitize_filename,
    generate_filename,
    url_type_analyse,
    human_like_delay,
)


def download_drission(download_urls: list, download_filenames: list, download_folder):
    success_count = 0

    for i, (file_url, file_name) in enumerate(zip(download_urls, download_filenames), 1):
        page = None
        try:
            page = SessionPage()
            page.set.headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8',
                'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
                'Referer': prc_url,
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1'
            }
            response = page.download(file_url, download_folder)

            if response[0] == "success":
                if file_name:
                    os.rename(response[1], os.path.join(os.path.dirname(response[1]), file_name))
                success_count += 1
            else:
                # (False, '状态码：xxx')
                logging.log(logging.WARNING, f"{file_url}下载失败")

            human_like_delay(1.5, 3.5)

        except Exception as e:
            logging.log(logging.WARNING, f"{file_url}下载失败\n原因:{e}")
            continue
        finally:
            try:
                page.close()
            except Exception:
                pass

    return success_count


def related_page(browser, url):
    print(f"🔶 正在获取相关页面{url}的链接")
    page = browser.new_tab()

    try:
        page.get(url, timeout=5)
        page_content = page.ele(".easysite-news-text")

        if page_content:
            res = []
            for link in page_content.eles('tag:a'):
                href = link.link
                if href:
                    file_extensions = ['.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt',
                                       '.pptx', '.zip', '.rar', '.7z', '.txt', '.csv']
                    if any(href.lower().endswith(ext) for ext in file_extensions):
                        if href.startswith('/'):
                            file_url = urljoin(prc_url, href)
                        elif not href.startswith(('http', 'https')):
                            file_url = urljoin(prc_url, href)
                        else:
                            file_url = href
                        if link.text:
                            file_name = sanitize_filename(link.text)
                            # 判断文件是否有后缀
                            _, ext = os.path.splitext(file_name)
                            if not bool(ext):
                                _, ext = os.path.splitext(urlparse(href).path)
                                file_name = file_name + ext
                        else:
                            file_name = None
                        res.append((file_url, file_name))
            return res
        else:
            logging.log(logging.WARNING, f'无法定位相关页{url}的内容')
            return None
    except Exception as e:
        logging.log(logging.WARNING, f"相关页{url}爬取失败: {e}")
        return None
    finally:
        try:
            page.close()
        except Exception:
            pass


def process_page(browser, url, path):
    page = browser.new_tab()
    try:
        page.get(url, timeout=5)
        print(f"页面标题: {page.title}")

        with open(os.path.join(path, "outline"), "w", encoding="utf-8") as f:
            f.write(page.title)
            f.write("\n")
            f.write(page.url)

        download_url_list = []
        download_name_list = []

        # 处理正文内容
        try:

            page_content = page.ele(".easysite-news-text", timeout=5)
            if not page_content:
                page_content = page.ele("#content", timeout=5)

            # 处理所有图片
            img_content = page_content.eles('tag:img')
            if len(img_content) > 0:
                for img_ele in img_content:
                    img_src = img_ele.attr('src')
                    img_url = urljoin(prc_url, img_src)

                    if img_ele.attr('alt'):
                        img_name = sanitize_filename(img_ele.attr('alt'))
                        _, ext = os.path.splitext(urlparse(img_url).path)
                        img_name = img_name + ext
                    else:
                        img_name = None
                    download_url_list.append(img_url)
                    download_name_list.append(img_name)

            # 处理所有文件和相关链接
            related_content = page_content.eles('tag:a')
            if len(related_content) > 0:
                for related_ele in related_content:
                    link_href = related_ele.attr('href')
                    if link_href and not link_href.startswith(('http://', 'https://')):
                        link_url = urljoin(prc_url, link_href)
                    else:
                        link_url = link_href

                    url_type = url_type_analyse(link_url)
                    if url_type == "网页":
                        res = related_page(browser, link_url)
                        if res:
                            for r in res:
                                download_url_list.append(r[0])
                                download_name_list.append(r[1])
                    elif url_type == "文件":
                        if related_ele.text:
                            file_name = sanitize_filename(related_ele.text)
                            # 判断文件是否有后缀
                            _, ext = os.path.splitext(file_name)
                            if not bool(ext):
                                _, ext = os.path.splitext(urlparse(link_url).path)
                                file_name = file_name + ext
                        else:
                            file_name = None
                        download_url_list.append(link_url)
                        download_name_list.append(file_name)
                    else:
                        continue
        except Exception as e:
            logging.log(logging.WARNING, f"详细内容页(正文){url}爬取失败: {e}")

        # 处理正文内容下面的相关链接
        try:
            page_related = page.ele('.easysite-related-news', timeout=5)
            related_content = page_related.eles('tag:a')
            if len(related_content) > 0:
                for related_ele in related_content:
                    link_href = related_ele.attr('href')
                    if link_href and not link_href.startswith(('http://', 'https://')):
                        link_url = urljoin(prc_url, link_href)
                    else:
                        link_url = link_href
                    res = related_page(browser, link_url)
                    if res:
                        for r in res:
                            download_url_list.append(r[0])
                            download_name_list.append(r[1])
        except Exception:
            pass

        # 下载所有找到的文件
        if download_url_list and download_name_list and len(download_url_list) == len(download_name_list):
            print(f"🎺 发现 {len(download_url_list)} 个文件待下载")

            download_dir = os.path.join(path, "files")
            os.makedirs(download_dir, exist_ok=True)

            success_count = download_drission(
                download_url_list,
                download_name_list,
                os.path.abspath(download_dir),
            )
            print(f"🎺文件下载完成: {success_count}/{len(download_name_list)} 个文件下载成功")
        else:
            logging.log(logging.WARNING, f"详细内容页{url}未发现文件")

    except Exception as e:
        logging.log(logging.WARNING, f"详细内容页(网页){url}爬取失败: {e}")
    finally:
        try:
            page.close()
        except Exception:
            pass


def process_file(url, path):
    _, ext = os.path.splitext(urlparse(url).path)
    download_drission([url], [generate_filename() + ext], path)


def crawl_detail(browser, url: str, page_num: int, list_num: int):
    """爬取详情页内容"""
    print(f"🐲 第{page_num}页, 第{list_num}条, 链接{url}")
    page_folder = f"./downloads/page_{(page_num - 1) * 10 + list_num}"
    os.makedirs(page_folder, exist_ok=True)

    url_type = url_type_analyse(url)
    if url_type == "网页":
        process_page(browser, url, os.path.abspath(page_folder))
    elif url_type == "文件":
        process_file(url, os.path.abspath(page_folder))
    else:
        return


def crawl_func():
    browser = ChromiumPage()
    page = browser.new_tab()

    for i in range(1, 123):
        list_url = ""
        print(f"🎺 正在获得{list_url}的所有列表项")
        # 获取当前url页面
        page.get(list_url)
        # 定位当前url页面下的ul
        ul = page.ele('xpath:/html/body/div[5]/div/div[2]/div/div[2]/ul')
        if not ul: exit("‼️未能定位到相关列表")
        # 定位当前ul的所有li/a
        pages = []
        for li in ul.eles('tag:li'):
            link_ele = li.ele('tag:a')
            if link_ele:
                href = link_ele.link
                full_url = urljoin(prc_url, href)
                pages.append(full_url)
        human_like_delay(1, 2)
        # 爬取当前li/a的页面内容
        for j, p in enumerate(pages, start=1):
            crawl_detail(browser, p, i, j)
            human_like_delay(2, 3)
            if random.random() < 0.5:
                human_like_delay(2, 4)
    try:
        page.close()
        browser.quit()
    except Exception:
        pass


prc_url = ""
os.makedirs('./downloads', exist_ok=True)

crawl_func()
