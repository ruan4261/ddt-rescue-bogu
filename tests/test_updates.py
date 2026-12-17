import io
from http.client import IncompleteRead
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from rescue_bogu.updates import LATEST_URL, REPO_URL, TAGS_URL, VERSION_URL, check_update


def response(data=b"", more=False, url=LATEST_URL):
    stream = io.BytesIO(data if isinstance(data, bytes) else json.dumps(data).encode())
    stream.geturl = lambda: url
    stream.headers = {"Link": '<next>; rel="next"'} if more else {}
    return stream


@patch("rescue_bogu.updates.urlopen")
class UpdateTests(unittest.TestCase):
    def test_web_redirect_stops_before_api_even_when_up_to_date(self, fetch):
        for current, expected in (("1.0.9", "有更新可用"), ("1.0.10", "已为最新版本"), ("1.1.0", "高于")):
            with self.subTest(current=current):
                fetch.reset_mock()
                target = REPO_URL + "/releases/tag/v1.0.10"
                fetch.return_value = response(url=target + "?source=latest")
                status = check_update(current)
                self.assertIn(expected, status.message)
                self.assertEqual(status.release_url, target if current == "1.0.9" else None)
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(fetch.call_args.args[0].full_url, LATEST_URL)

    def test_reject_non_release_redirects(self, fetch):
        for target in (LATEST_URL, REPO_URL + "/releases/tag/v1.9.0-beta",
                       "https://github.com/user/fork/releases/tag/v9.9.9",
                       REPO_URL.replace("github.com", "github.com.example.org") + "/releases/tag/v9.9.9"):
            with self.subTest(target=target):
                fetch.reset_mock()
                fetch.side_effect = [response(url=target), response([{"name": "v1.1.0"}])]
                self.assertEqual(check_update("1.0.9").release_url, REPO_URL + "/releases/tag/v1.1.0")
                self.assertEqual(fetch.call_count, 2)

    def test_latest_stable_tag_across_pages(self, fetch):
        fetch.side_effect = [
            TimeoutError(),
            response([{"name": "v1.0.9"}, {"name": "v2.0.0-beta"}], more=True),
            response([{"name": "v1.0.10"}, {"name": "other"}]),
        ]
        status = check_update("1.0.9")
        self.assertIn("有更新可用", status.message)
        self.assertEqual(status.release_url, REPO_URL + "/releases/tag/v1.0.10")
        self.assertEqual(fetch.call_args.args[0].full_url, TAGS_URL + "&page=2")
        self.assertGreater(fetch.call_args.kwargs["timeout"], 0)

    def test_api_success_after_web_error(self, fetch):
        for data, message in [
            ([{"name": "1.0.9"}], "已为最新版本"),
            ([{"name": "v1.0.9"}], "已为最新版本"),
            ([{"name": "v1.0.8"}], "高于"),
        ]:
            with self.subTest(data=data):
                fetch.side_effect = [URLError("offline"), response(data)]
                status = check_update("1.0.9")
                self.assertIn(message, status.message)
                self.assertIsNone(status.release_url)

    def test_rate_limited_or_invalid_api_falls_back_to_raw_source(self, fetch):
        for failure in (HTTPError(TAGS_URL, 403, "rate limit", {}, None),
                        HTTPError(TAGS_URL, 429, "limit", {}, None), IncompleteRead(b""),
                        response([]), response([{"name": "v2.0.0/../../"}]),
                        response({"message": "invalid"}), response(b"<html>login")):
            with self.subTest(failure=failure):
                fetch.reset_mock()
                fetch.side_effect = [TimeoutError(), failure,
                                     response(b"__version__ = '1.0.10'\r\nraise RuntimeError()")]
                status = check_update("1.0.9")
                self.assertEqual(status.message, "仓库有新版 · v1.0.10")
                self.assertEqual(status.release_url, REPO_URL + "/releases")
                self.assertEqual([call.args[0].full_url for call in fetch.call_args_list],
                                 [LATEST_URL, TAGS_URL + "&page=1", VERSION_URL])

    def test_failed_pagination_does_not_use_partial_tag_list(self, fetch):
        fetch.side_effect = [TimeoutError(), response([{"name": "v1.0.8"}], more=True),
                             TimeoutError(), response(b'__version__ = "1.1.0"\n')]
        self.assertEqual(check_update("1.1.0").message, "已为最新版本")

    def test_invalid_version_file(self, fetch):
        for raw in (b"", b"\xff", b"__version__ = '2.0.0-beta'", b"__version__ = make_version()"):
            fetch.side_effect = [TimeoutError(), TimeoutError(), response(raw)]
            self.assertEqual(check_update().message, "检查更新失败")

    def test_connection_errors_are_not_reported_as_up_to_date(self, fetch):
        for error in [
            URLError("offline"),
            URLError(TimeoutError()),
            TimeoutError(),
            HTTPError(TAGS_URL, 403, "forbidden", {}, None),
            HTTPError(TAGS_URL, 429, "limit", {}, None),
            HTTPError(TAGS_URL, 502, "error", {}, None),
        ]:
            with self.subTest(error=error):
                fetch.reset_mock()
                fetch.side_effect = error
                status = check_update()
                self.assertEqual(fetch.call_count, 3)
                self.assertEqual(status.message, "检查更新失败")
                self.assertIsNone(status.release_url)
