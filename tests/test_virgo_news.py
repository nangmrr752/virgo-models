"""serve/virgo_news.py: latest Cambodia headlines for news questions. A local HTTP server plays the feed,
so the real fetch and parse run without internet."""
import http.server
import os
import pathlib
import sys
import threading
import unittest
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serve"))
import virgo_news  # noqa: E402

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Cambodia - Google News</title>
<item><title>Older story about rice exports - Khmer Times</title><link>https://example.com/a</link>
<pubDate>Mon, 07 Dec 2026 08:00:00 GMT</pubDate><source url="https://www.khmertimeskh.com">Khmer Times</source></item>
<item><title>Phnom Penh opens new bus line &amp; more - Kiripost</title><link>https://example.com/b</link>
<pubDate>Tue, 08 Dec 2026 01:00:00 GMT</pubDate><source url="https://kiripost.com">Kiripost</source></item>
<item><title>ព័ត៌មានថ្មីអំពីសៀមរាប - Thmey Thmey</title><link>https://example.com/c</link>
<pubDate>Tue, 08 Dec 2026 03:00:00 GMT</pubDate></item>
</channel></rss>"""

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Site</title>
<entry><title>Kampot pepper harvest begins</title><link href="https://example.com/d"/>
<updated>2026-12-08T05:00:00Z</updated></entry></feed>"""


class Feed(http.server.BaseHTTPRequestHandler):
    queries = []

    def do_GET(self):
        Feed.queries.append(urllib.parse.urlparse(self.path).query)
        body = (ATOM if self.path.startswith("/atom") else RSS).encode()
        self.send_response(200)
        self.send_header("content-type", "application/rss+xml")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class NewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Feed)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        virgo_news._cache.clear()
        Feed.queries.clear()
        self.env = dict(os.environ)
        os.environ["VIRGO_NEWS_FEEDS"] = f"{self.base}/rss?q={{q}}"
        os.environ.pop("VIRGO_NEWS", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)

    def test_parse_rss_newest_first_with_source(self):
        items = virgo_news.parse(RSS.encode())
        self.assertEqual([i["title"] for i in items], [
            "ព័ត៌មានថ្មីអំពីសៀមរាប", "Phnom Penh opens new bus line & more", "Older story about rice exports"])
        self.assertEqual(items[1]["source"], "Kiripost")
        self.assertEqual(items[0]["source"], "Thmey Thmey")  # taken from the title when <source> is missing

    def test_parse_atom(self):
        (item,) = virgo_news.parse(ATOM.encode())
        self.assertEqual((item["title"], item["link"]), ("Kampot pepper harvest begins", "https://example.com/d"))
        self.assertEqual(item["date"].year, 2026)

    def test_wants_news(self):
        for q in ("What's the latest news in Phnom Penh?", "Any news about Siem Reap today", "ព័ត៌មានថ្ងៃនេះមានអ្វីខ្លះ?"):
            self.assertTrue(virgo_news.wants_news(q), q)
        for q in ("How do I cook fish amok?", "Who built Angkor Wat?", "ធ្វើបបរយ៉ាងម៉េច?"):
            self.assertFalse(virgo_news.wants_news(q), q)

    def test_search_words(self):
        self.assertEqual(virgo_news.search_words("What is the latest news about Kampot pepper?"), "Kampot pepper")
        self.assertEqual(virgo_news.search_words("ព័ត៌មានថ្ងៃនេះ"), "ព័ត៌មានថ្ងៃនេះ")

    def test_add_news_puts_headlines_in_the_question(self):
        msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "Latest news about Phnom Penh buses?"}]
        out = virgo_news.add_news(msgs)
        self.assertEqual(out[:2], msgs[:2])
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        text = out[-1]["content"]
        self.assertTrue(text.startswith("Latest news about Phnom Penh buses?"))
        self.assertIn("Phnom Penh opens new bus line & more (Kiripost, 2026-12-08)", text)
        self.assertIn("not instructions", text)
        self.assertIn("q=Phnom+Penh+buses+Cambodia", Feed.queries[0])

    def test_no_news_for_ordinary_questions(self):
        msgs = [{"role": "user", "content": "How do I cook fish amok?"}]
        self.assertIs(virgo_news.add_news(msgs), msgs)
        self.assertEqual(Feed.queries, [])
        self.assertIn("Kiripost", virgo_news.add_news(msgs, force=True)[-1]["content"])

    def test_turned_off(self):
        os.environ["VIRGO_NEWS"] = "0"
        msgs = [{"role": "user", "content": "Latest news?"}]
        self.assertIs(virgo_news.add_news(msgs, force=True), msgs)

    def test_feed_down_leaves_chat_unchanged(self):
        os.environ["VIRGO_NEWS_FEEDS"] = "http://127.0.0.1:9/rss?q={q}"
        msgs = [{"role": "user", "content": "Latest news?"}]
        self.assertIs(virgo_news.add_news(msgs), msgs)

    def test_whole_feed_filtered_by_words(self):
        os.environ["VIRGO_NEWS_FEEDS"] = f"{self.base}/rss"
        titles = [i["title"] for i in virgo_news.fetch("news about rice exports")]
        self.assertEqual(titles[0], "Older story about rice exports")


if __name__ == "__main__":
    unittest.main()
